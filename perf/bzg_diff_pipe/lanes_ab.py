#!/usr/bin/env python3
"""In-process ABBA of `diff_lanes` (bzg-diff-pipe): 2W folds as two lone width-W batches vs one 2W batch whose
rollout runs as two lockstep lanes. Same fold as step_bubble.py (cfcb_512, 3 recycles, 200 steps, 1 sample,
trace on). Per arm: wall, diffusion seconds (sampler entry to exit), AICLK sampled at 20 Hz during the arm, and
the per-sample digests of the final coordinates (TT_BIO_SAMPLE_DIGEST). Bit-exact = the lanes arm's 2W
digests equal the serial arm's, in order.
"""
from __future__ import annotations

import argparse, json, os, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bzg_power"))
import opburn as O  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E, boltz2 as B2
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tempfile
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    S = O.Sampler(umd_index_to_dev_node()[chip]).start()
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-lanes-"))
    seq = O._sequence(O.FIXTURE)
    paths = []
    for i in range(2 * a.width):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-lanes", cfg)
    state.pfn = lambda *x, **k: None
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    _lever = T.lever
    diff = []
    _sample, _lanes = B2.AtomDiffusion.sample, B2.AtomDiffusion.sample_lanes

    def timed(fn):
        def w(*x, **k):
            t = time.perf_counter(); r = fn(*x, **k); diff.append(time.perf_counter() - t); return r
        return w
    B2.AtomDiffusion.sample, B2.AtomDiffusion.sample_lanes = timed(_sample), timed(_lanes)
    lanes_used = []

    def arm(name, dig):
        os.environ["TT_BIO_SAMPLE_DIGEST"] = dig
        Path(dig).unlink(missing_ok=True)
        diff.clear()
        on = name == "lanes"
        T.lever = (lambda n: True if n == "diff_lanes" else _lever(n)) if on else \
                  (lambda n: False if n == "diff_lanes" else _lever(n))
        t0 = time.perf_counter()
        with state._maybe_ref_bf16():
            if on:
                torch.manual_seed(0); state.model.predict_many(batches)
            else:
                for h in (batches[:a.width], batches[a.width:]):
                    torch.manual_seed(0); state.model.predict_many(h)
        t1 = time.perf_counter()
        T.lever = _lever
        lines = [l.split()[-1] for l in Path(dig).read_text().splitlines()]
        clk = O.summ(S.window(t0, t1), S.pmax)
        return dict(arm=name, wall_s=round(t1 - t0, 3), s_per_fold=round((t1 - t0) / (2 * a.width), 4),
                    diffusion_s=round(sum(diff), 3), n_rollouts=len(diff), digests=lines,
                    **{f"clk_{k}": v for k, v in clk.items()})

    out = dict(chip=chip, width=a.width, levers=os.environ.get("TT_BIO_LEVERS"),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), legs=[])
    dig = str(Path(a.out).with_suffix(".dig"))
    for name in ("serial", "lanes"):                   # warm both arms (the lanes arm builds its second lane)
        out.setdefault("warm", []).append({k: v for k, v in arm(name, dig).items() if k != "digests"})
    for p in range(a.pairs):
        order = ("serial", "lanes") if p % 2 == 0 else ("lanes", "serial")
        for name in order:
            leg = arm(name, dig); leg["pair"] = p
            out["legs"].append(leg)
            Path(a.out).write_text(json.dumps(out, indent=1))
            print(json.dumps({k: v for k, v in leg.items() if k != "digests"}), flush=True)
    ser = [l for l in out["legs"] if l["arm"] == "serial"]
    lan = [l for l in out["legs"] if l["arm"] == "lanes"]
    pd = [lan[i]["s_per_fold"] - ser[i]["s_per_fold"] for i in range(min(len(ser), len(lan)))]
    dd = [(lan[i]["diffusion_s"] - ser[i]["diffusion_s"]) / (2 * a.width) for i in range(len(pd))]
    out["summary"] = dict(
        paired_delta_s_per_fold_med=round(statistics.median(pd), 4), pairs_negative=sum(x < 0 for x in pd),
        paired_diffusion_delta_s_per_fold_med=round(statistics.median(dd), 4),
        serial_s_per_fold_med=statistics.median(l["s_per_fold"] for l in ser),
        lanes_s_per_fold_med=statistics.median(l["s_per_fold"] for l in lan),
        digests_equal_all=all(l["digests"] == ser[0]["digests"] for l in out["legs"]),
        serial_self_equal=all(l["digests"] == ser[0]["digests"] for l in ser),
        lanes_self_equal=all(l["digests"] == lan[0]["digests"] for l in lan),
        aiclk_med_serial=statistics.median(l["clk_aiclk_med"] for l in ser),
        aiclk_med_lanes=statistics.median(l["clk_aiclk_med"] for l in lan))
    S.stop()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
