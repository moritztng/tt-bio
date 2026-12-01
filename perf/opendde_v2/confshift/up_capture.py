"""Upstream OpenDDE v2 fp32 on CPU for one quality case, capturing the confidence head's inputs and logits.
CONFIDENTIAL (perf/opendde_v2). Runs inside the opendde-v2-ref venv on qb2:

    cd ~/conf/opendde-v2/ref && OPENDDE_ROOT_DIR=$PWD/root nice -n 19 venv/bin/python -I \
        <this> --job <case.json> --seed 42 --out <dir> [--threads 8]

The job's relative MSA paths are resolved against the job file's directory. Writes <out>/conf_seed<S>.pt with
{"kwargs": confidence_head kwargs (s_inputs, s_trunk, z_trunk, x_pred_coords, input_feature_dict, ...),
"output": its logits}, plus upstream's own prediction dump (summary confidences) under <out>/dump."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


def _abs_paths(job, base):
    for ent in job["sequences"]:
        for v in ent.values():
            for k in ("pairedMsaPath", "unpairedMsaPath"):
                if isinstance(v, dict) and v.get(k) and not Path(v[k]).is_absolute():
                    v[k] = str(base / v[k])
    return job


def _detach(o):
    if torch.is_tensor(o):
        return o.detach().cpu().clone()
    if isinstance(o, dict):
        return {k: _detach(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_detach(v) for v in o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ckpt", default=str(Path.home() / "conf/opendde-v2/drop/opendde_v2_rc_bf16.pt"))
    ap.add_argument("--msa", type=int, default=1)
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--sample", type=int, default=5,
                    help="trunk-only arms use --step 2 --sample 1: the hook still captures the trunk tensors, and mix.py "
                         "scores them against another run's coordinates")
    ap.add_argument("--round", default="none", choices=["none", "z", "sz", "op"],
                    help="round the trunk pairformer blocks' outputs to bf16 (z only, or s and z): emulates bf16 "
                         "storage of the residual stream between blocks; op: also round every residual add inside the pairformer and MSA "
                         "blocks (z and m), as the device stores each op's sum in bf16")
    ap.add_argument("--triatt_gain", type=float, default=1.0,
                    help="scale every TriangleAttention update (trunk, MSA, template) by this factor: emulates the "
                         "device's measured tri-att under-gain (~0.98 on the HiFi2 fused SDPA)")
    ap.add_argument("--taps", default="",
                    help="comma list of trunk taps saved from the LAST recycle to <out>/taps_seed<S>.pt: msa, template, "
                         "or a pairformer block index (e.g. msa,template,0,12,24,47); pf_in / msa_in: that stage's input; pf_in_all / "
                         "pf_out_all: the pairformer input / output (s, z) of EVERY cycle, as lists")
    ap.add_argument("--record_rows", action="store_true",
                    help="save every cycle's sampled MSA row indices to taps['rows'] (list, one LongTensor per cycle)")
    ap.add_argument("--trunk_only", action="store_true",
                    help="save {s_inputs, s_trunk, z_trunk} (+ taps) to conf_seed<S>.pt as soon as the trunk returns and "
                         "exit: skips diffusion and the head, which swap-thrashed a 30 GB box into the OOM killer")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from runner.batch_inference import build_predict_config
    from runner.inference import InferenceRunner
    from opendde.utils.seed import seed_everything

    jp = Path(a.job).resolve()
    job = _abs_paths(json.loads(jp.read_text())[0], jp.parent)
    out = Path(a.out)
    (out / "dump").mkdir(parents=True, exist_ok=True)
    cfg = build_predict_config(out_dir=str(out / "dump"), dtype="fp32", device="cpu", model_name="opendde_v2",
                               load_checkpoint_path=a.ckpt, trimul_kernel="torch", triatt_kernel="torch",
                               enable_tf32=False, use_msa=bool(a.msa), cycle=10, step=a.step, sample=a.sample)
    rnr = InferenceRunner(cfg)
    got = []
    h = rnr.model.confidence_head.register_forward_hook(
        lambda m, args, kwargs, output: got.append({"args": _detach(args), "kwargs": _detach(kwargs),
                                                    "output": _detach(output)}), with_kwargs=True)
    rh = []
    if a.round in ("z", "sz", "op"):
        def _rnd(m, args, output):
            s_, z_ = output
            r = lambda t: t if t is None else t.to(torch.bfloat16).to(t.dtype)
            return (r(s_) if a.round in ("sz", "op") else s_), r(z_)
        rh = [b.register_forward_hook(_rnd) for b in rnr.model.pairformer_stack.blocks]
    if a.round == "op":
        import opendde.model.modules.pairformer as P
        _add = P.dropout_add_rowwise
        P.dropout_add_rowwise = lambda r_, x_, p_, t_: _add(r_, x_, p_, t_).to(torch.bfloat16).to(r_.dtype)
        _b = lambda m, args, output: tuple(t if t is None else t.to(torch.bfloat16).to(t.dtype) for t in output)
        rh += [b.register_forward_hook(_b) for b in rnr.model.msa_module.blocks]
    if a.triatt_gain != 1.0:
        from opendde.model.triangular.triangular import TriangleAttention
        rh += [m.register_forward_hook(lambda m_, ar_, out_: out_ * a.triatt_gain)
               for m in rnr.model.modules() if isinstance(m, TriangleAttention)]
        print(f"[up_capture] triatt_gain {a.triatt_gain} on {len(rh)} hooks", flush=True)
    taps = {}
    if a.record_rows:
        # Each cycle's sampled alignment rows, so a TT fold can replay exactly upstream's draws: an index column
        # rides through the subsample's own index_select, so the rows are the ones the module read, not a re-draw.
        import opendde.model.modules.pairformer as P
        _sub = P.subsample_msa_feature_dict_valid_first

        def _rec(feat_dict, dim_dict, **kw):
            n = feat_dict["msa"].shape[-2]
            out_ = _sub({**feat_dict, "_row": torch.arange(n)[:, None]}, {**dim_dict, "_row": -2}, **kw)
            taps.setdefault("rows", []).append(out_.pop("_row")[:, 0].clone())
            return out_
        P.subsample_msa_feature_dict_valid_first = _rec
    for t in filter(None, a.taps.split(",")):
        if t in ("pf_in_all", "pf_out_all"):
            # Every cycle's pairformer_stack input / output (s, z), one entry per cycle, for a per-cycle injection.
            mod = rnr.model.pairformer_stack
            if t == "pf_in_all":
                rh.append(mod.register_forward_pre_hook(
                    lambda m, ar, kw: taps.setdefault("pf_in_all", []).append(_detach((ar[0], ar[1]))), with_kwargs=True))
            else:
                rh.append(mod.register_forward_hook(
                    lambda m, ar, out_: taps.setdefault("pf_out_all", []).append(_detach(tuple(out_[:2])))))
            continue
        if t in ("pf_in", "msa_in"):
            # A stage's INPUT on the last cycle (each cycle overwrites): pairformer_stack(s, z) / msa_module z.
            mod = rnr.model.pairformer_stack if t == "pf_in" else rnr.model.msa_module
            pick = (lambda ar, kw: (ar[0], ar[1])) if t == "pf_in" else (lambda ar, kw: kw.get("z", ar[1] if len(ar) > 1 else None))
            rh.append(mod.register_forward_pre_hook(
                lambda m, ar, kw, t=t, pick=pick: taps.__setitem__(t, _detach(pick(ar, kw))), with_kwargs=True))
            continue
        named = {"msa": rnr.model.msa_module, "template": rnr.model.template_embedder}
        mod = named[t] if t in named else rnr.model.pairformer_stack.blocks[int(t)]
        rh.append(mod.register_forward_hook(lambda m, args, output, t=t: taps.__setitem__(t, _detach(output))))
    if a.trunk_only:
        trunk_fn = rnr.model.get_pairformer_output

        def _trunk_then_exit(*args, **kwargs):
            s_inputs, s_, z_ = trunk_fn(*args, **kwargs)
            torch.save({"s_inputs": _detach(s_inputs), "s_trunk": _detach(s_), "z_trunk": _detach(z_)},
                       out / f"conf_seed{a.seed}.pt")
            if taps:
                torch.save(taps, out / f"taps_seed{a.seed}.pt")
            print(f"[up_capture] {job['name']} seed {a.seed}: trunk saved, round={a.round}, {time.time() - t0:.0f} s",
                  flush=True)
            os._exit(0)  # a runner try/except must not swallow it
        rnr.model.get_pairformer_output = _trunk_then_exit
    seed_everything(seed=a.seed, deterministic=rnr.configs.deterministic)
    t0 = time.time()
    rnr.predict_job(job, a.seed)
    h.remove()
    for x in rh:
        x.remove()
    torch.save(got[-1] if got else None, out / f"conf_seed{a.seed}.pt")
    if taps:
        torch.save(taps, out / f"taps_seed{a.seed}.pt")
    print(f"[up_capture] {job['name']} seed {a.seed}: {len(got)} head calls, round={a.round}, {time.time() - t0:.0f} s", flush=True)
    return 0 if got else 1


if __name__ == "__main__":
    sys.exit(main())
