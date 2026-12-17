#!/usr/bin/env python3
"""Root-cause B=16 vs B=8 step-0 numerical difference and probe width ceiling B=20, 24, 32 on current main."""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ceiling-widths", default="20,24,32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    import ttnn
    import clocksample
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.boltz2 as B2
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS = 3
    tt_baseline.SAMPLING_STEPS = 200
    tt_baseline.DIFFUSION_SAMPLES = 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")
    arch = T.arch_name()

    git_sha = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    ceiling_widths = [int(x) for x in a.ceiling_widths.split(",") if x.strip()]
    nmax = max([16] + ceiling_widths)
    work = Path(tempfile.mkdtemp(prefix="bzg-b16-diag-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(nmax):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n"
        )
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
    state.bind_run("bzg-b16-diag", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    rec: dict = {
        "host": socket.gethostname(),
        "chip": os.environ.get("TT_VISIBLE_DEVICES"),
        "git": git_sha,
        "arch": arch,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "step0_diag": {},
        "ceiling": {},
    }

    def dump():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, out_path)

    dump()

    # --- Part 1: Single-step diffusion comparison B=8 vs B=12 vs B=16 ---
    print("=== Part 1: Single-step diffusion parity B=8 vs B=12 vs B=16 ===", flush=True)
    # Run trunk + conditioning once for folds 0..15 by invoking _fold_steps directly under model levers
    kws = []
    with T.levers(model._levers), state._maybe_ref_bf16():
        for i in range(16):
            gen = model._fold_steps(batches[i], 3, 200, 1, None, False)
            kws.append(next(gen))
            gen.close()

    def _stack_keep(parts):
        if not isinstance(parts[0], ttnn.Tensor):
            return torch.cat(parts, dim=0)
        return ttnn.concat(parts, dim=0)

    keys = kws[0]["diffusion_conditioning"]["to_keys"]
    n_atoms = int(kws[0]["atom_mask"].shape[1])
    g_cpu = torch.Generator(device="cpu").manual_seed(1234)
    r_full = torch.randn((16, n_atoms, 3), generator=g_cpu, dtype=torch.float32) * 10.0
    t_hat = 120.0

    # Capture sub-module outputs on the single step to pinpoint any B=16 divergence
    stage_taps: dict = {}
    dm = model.structure_module.score_model.module
    tap_ids = {
        id(dm.encoder): "encoder",
        id(dm.token_transformer): "token_transformer",
        id(dm.decoder): "decoder",
    }
    orig_dt_call = T.DiffusionTransformer.__call__

    def _tapped_dt_call(self, *args, **kwargs):
        out = orig_dt_call(self, *args, **kwargs)
        active = stage_taps.get("_active")
        sname = tap_ids.get(id(self))
        if active is not None and sname is not None:
            stage_taps[active][sname] = ttnn.to_torch(out).detach().float().cpu()
        return out

    T.DiffusionTransformer.__call__ = _tapped_dt_call

    def one_step_out(B: int, trace: bool = True, tap: bool = False):
        sub_kws = kws[:B]
        conds = [k["diffusion_conditioning"] for k in sub_kws]
        dc = dict(
            to_keys=keys,
            **{n: _stack_keep([c[n] for c in conds])
               for n in ("q", "c", "atom_enc_bias", "atom_dec_bias", "token_trans_bias")},
        )
        feats_b = {n: _stack_keep([k["feats"][n] for k in sub_kws]) for n in ("atom_pad_mask", "atom_to_token")}
        s_trunk = _stack_keep([k["s_trunk"] for k in sub_kws])
        s_inputs = _stack_keep([k["s_inputs"] for k in sub_kws])
        for m in model.modules():
            if hasattr(m, "reset_static_cache"):
                m.reset_static_cache()
        orig_dt = model.structure_module._diffusion_trace
        model.structure_module._diffusion_trace = trace
        if tap:
            stage_taps[B] = {}
            stage_taps["_active"] = B
        try:
            with state._maybe_ref_bf16():
                out = model.structure_module.preconditioned_network_forward(
                    r_full[:B].clone(),
                    t_hat,
                    network_condition_kwargs=dict(
                        multiplicity=B,
                        s_trunk=s_trunk,
                        s_inputs=s_inputs,
                        feats=feats_b,
                        diffusion_conditioning=dc,
                    ),
                )
        finally:
            stage_taps["_active"] = None
            model.structure_module._diffusion_trace = orig_dt
        ttnn.synchronize_device(dev)
        res = out.detach().float().cpu()
        for m in model.modules():
            if hasattr(m, "reset_static_cache"):
                m.reset_static_cache()
        for t in (*dc.values(), *feats_b.values(), s_trunk, s_inputs):
            if isinstance(t, ttnn.Tensor):
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        return res

    try:
        with T.levers(model._levers):
            out8 = one_step_out(8, trace=True, tap=False)
            out12 = one_step_out(12, trace=True, tap=False)
            out16 = one_step_out(16, trace=True, tap=False)
            if not torch.equal(out16[:8], out8):
                out8_e = one_step_out(8, trace=False, tap=True)
                out12_e = one_step_out(12, trace=False, tap=True)
                out16_e = one_step_out(16, trace=False, tap=True)
                rec["step0_diag"]["eager_vs_traced"] = {
                    "B8_equal": bool(torch.equal(out8_e, out8)),
                    "B12_equal": bool(torch.equal(out12_e, out12)),
                    "B16_equal": bool(torch.equal(out16_e, out16)),
                }
                print(f"  [eager_vs_traced] {rec['step0_diag']['eager_vs_traced']}", flush=True)
    finally:
        T.DiffusionTransformer.__call__ = orig_dt_call

    for name, o in (("B12_vs_B8", out12[:8]), ("B16_vs_B8", out16[:8])):
        diff = (o - out8).abs()
        n_diff = int((diff > 0).sum().item())
        tot = int(diff.numel())
        per_row_max = [round(float(diff[i].max().item()), 6) for i in range(8)]
        per_row_rms = [round(float(torch.sqrt(((o[i] - out8[i]) ** 2).sum(-1).mean()).item()), 6) for i in range(8)]
        rec["step0_diag"][name] = {
            "equal": bool(torch.equal(o, out8)),
            "max_abs": round(float(diff.max().item()), 6),
            "mean_abs": round(float(diff.mean().item()), 6),
            "rms_A": round(float(torch.sqrt(((o - out8) ** 2).sum(-1).mean()).item()), 6),
            "n_nonzero": n_diff,
            "total_elems": tot,
            "frac_nonzero": round(n_diff / tot, 6),
            "per_row_max": per_row_max,
            "per_row_rms": per_row_rms,
        }
        print(f"  [{name}] {rec['step0_diag'][name]}", flush=True)
    # Stage-by-stage comparison on rows 0..7
    rec["step0_diag"]["stages"] = {}
    for sname in ("encoder", "token_transformer", "decoder"):
        if sname in stage_taps.get(8, {}) and sname in stage_taps.get(16, {}):
            t8 = stage_taps[8][sname]
            srec = {}
            for B_other in (12, 16):
                if sname not in stage_taps.get(B_other, {}):
                    continue
                to = stage_taps[B_other][sname]
                # encoder/decoder may be [B*NW, W, D] or [B, N, D]; compare first len(t8) along dim 0
                n0 = t8.shape[0]
                d = (to[:n0] - t8).abs()
                srec[f"B{B_other}_vs_B8"] = {
                    "shape8": list(t8.shape),
                    "shape_other": list(to.shape),
                    "equal": bool(torch.equal(to[:n0], t8)),
                    "max_abs": round(float(d.max().item()), 6),
                    "mean_abs": round(float(d.mean().item()), 6),
                    "frac_nonzero": round(int((d > 0).sum().item()) / int(d.numel()), 6),
                }
            rec["step0_diag"]["stages"][sname] = srec
            print(f"  [stage {sname}] {srec}", flush=True)
    # Also check B=16 vs B=12 on rows 0..11!
    diff16_12 = (out16[:12] - out12).abs()
    rec["step0_diag"]["B16_vs_B12"] = {
        "equal": bool(torch.equal(out16[:12], out12)),
        "max_abs": round(float(diff16_12.max().item()), 6),
        "rms_A": round(float(torch.sqrt(((out16[:12] - out12) ** 2).sum(-1).mean()).item()), 6),
        "frac_nonzero": round(int((diff16_12 > 0).sum().item()) / int(diff16_12.numel()), 6),
    }
    print(f"  [B16_vs_B12] {rec['step0_diag']['B16_vs_B12']}", flush=True)
    dump()

    # Free trunk kws before ceiling sweep
    for k in kws:
        for v in k.values():
            if isinstance(v, ttnn.Tensor):
                try:
                    ttnn.deallocate(v)
                except Exception:
                    pass
            elif isinstance(v, dict):
                for vv in v.values():
                    if isinstance(vv, ttnn.Tensor):
                        try:
                            ttnn.deallocate(vv)
                        except Exception:
                            pass
    stage_taps.clear()
    del kws, out8, out12, out16
    gc.collect()

    # --- Part 2: Width ceiling sweep (B=20, 24, 32) ---
    step_rec: dict = {"sample_s": [], "step_ms": []}
    orig_sample = B2.AtomDiffusion.sample
    orig_ft = T.DiffusionModule.forward_traced

    def timed_sample(self, *args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_sample(self, *args, **kw)
        ttnn.synchronize_device(dev)
        step_rec["sample_s"].append(time.perf_counter() - t0)
        return out

    def timed_ft(self, *args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_ft(self, *args, **kw)
        ttnn.synchronize_device(dev)
        step_rec["step_ms"].append((time.perf_counter() - t0) * 1000.0)
        return out

    B2.AtomDiffusion.sample = timed_sample
    T.DiffusionModule.forward_traced = timed_ft

    for B in ceiling_widths:
        print(f"\n=== Ceiling probe B={B} ===", flush=True)
        entry: dict = {"width": B, "status": "running", "rounds": []}
        rec["ceiling"][str(B)] = entry
        dump()
        sub = batches[:B]
        try:
            for r_idx, tag in enumerate(("cold", "warm0")):
                step_rec["sample_s"].clear()
                step_rec["step_ms"].clear()
                torch.manual_seed(0)
                with clocksample.during(period=0.5) as clk:
                    t0 = time.perf_counter()
                    with state._maybe_ref_bf16():
                        preds = model.predict_many(sub)
                    ttnn.synchronize_device(dev)
                    wall_s = time.perf_counter() - t0
                s_clk = clk.summary()
                med_clk = min((v["median"] for v in s_clk.values()), default=None)
                min_clk = min((v["min"] for v in s_clk.values()), default=None)
                samp_s = step_rec["sample_s"][-1] if step_rec["sample_s"] else None
                st_ms = list(step_rec["step_ms"])
                steady_steps = st_ms[2:] if len(st_ms) > 4 else st_ms
                rinfo = {
                    "tag": tag,
                    "wall_s": round(wall_s, 4),
                    "s_per_fold": round(wall_s / B, 4),
                    "first_fold_latency_s": round(wall_s, 4),
                    "sample_s_per_fold": round(samp_s / B, 4) if samp_s is not None else None,
                    "non_diff_s_per_fold": round((wall_s - samp_s) / B, 4) if samp_s is not None else None,
                    "step_ms_median": round(statistics.median(steady_steps), 3) if steady_steps else None,
                    "step_ms_per_fold": round(statistics.median(steady_steps) / B, 3) if steady_steps else None,
                    "aiclk_median": med_clk,
                    "aiclk_min": min_clk,
                    "loadavg": [round(x, 2) for x in os.getloadavg()],
                    "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                }
                entry["rounds"].append(rinfo)
                print(
                    f"  [B={B} {tag}] s/fold={rinfo['s_per_fold']:.4f}  wall={rinfo['wall_s']:.1f}s  "
                    f"diff={rinfo['sample_s_per_fold']}  step={rinfo['step_ms_median']}({rinfo['step_ms_per_fold']}/f)  "
                    f"clk={med_clk}(min {min_clk})  rss={rinfo['maxrss_mb']}MB",
                    flush=True,
                )
                dump()
            entry["status"] = "ok"
        except Exception as exc:
            entry["status"] = "error"
            entry["error_type"] = type(exc).__name__
            entry["error"] = str(exc)
            entry["traceback"] = traceback.format_exc()
            print(f"  [B={B} ERROR] {type(exc).__name__}: {exc}", flush=True)
            for m in model.modules():
                if hasattr(m, "reset_static_cache"):
                    try:
                        m.reset_static_cache()
                    except Exception:
                        pass
            gc.collect()
        dump()

    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    print("\nDONE", out_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
