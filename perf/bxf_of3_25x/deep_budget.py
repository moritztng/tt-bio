#!/usr/bin/env python3
"""Sharp B=6 stage + trunk sub-op + diffusion per-step profiler for BXF-OF3-25X."""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

WT = Path(os.environ.get("W11_WT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "perf"))
sys.path.insert(0, str(WT / "scripts" / "gpu_vs_tt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--fixture", type=Path, default=WT / "perf/size512/fixtures/cfcb_512.yaml")
    args = ap.parse_args()

    import ttnn
    import tt_bio.bmm_res as BR
    import tt_bio.openfold3_host_prep as HP
    import tt_bio.pair_ln as PLN
    import tt_bio.pair_swiglu_ws as PWS
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_sdpa_tail as TAS
    import tt_bio.trimul_tail as TT
    from tt_bio.worker import (
        _WorkerState,
        _ensure_local_artifacts,
        openfold3_device_fold_many,
        openfold3_host_inputs,
    )

    cfg = dict(
        model="openfold3",
        fast=True,
        recycling_steps=3,
        sampling_steps=200,
        diffusion_samples=1,
        write_pae=False,
        seed=101,
    )
    _ensure_local_artifacts(cfg)
    st = _WorkerState("tenstorrent")
    st.load_model(cfg)
    model = st.model
    dev = model.device
    host = openfold3_host_inputs(args.fixture, cfg, model_name="openfold3")
    hosts = [host] * args.batch

    # 1. Warmup
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)

    # 2. Clean total (3 reps median)
    tot_ms = []
    for _ in range(3):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
        ttnn.synchronize_device(dev)
        tot_ms.append((time.perf_counter() - t0) * 1000.0 / args.batch)
    tot_ms.sort()

    # 3. Clean coarse stage timing (zero inner syncs!)
    stage_rec = collections.defaultdict(lambda: [0, 0.0])
    saved = []

    def _wrap_stage(obj, attr, label, bucket=stage_rec):
        if not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)

        def wrapped(*a, **kw):
            ttnn.synchronize_device(dev)
            s = time.perf_counter()
            r = orig(*a, **kw)
            ttnn.synchronize_device(dev)
            bucket[label][0] += 1
            bucket[label][1] += (time.perf_counter() - s) * 1000.0
            return r

        setattr(obj, attr, wrapped)
        saved.append((obj, attr, orig))

    def _restore():
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)
        saved.clear()

    _wrap_stage(model, "input_glue", "stage.input_glue")
    _wrap_stage(model, "trunk", "stage.trunk")
    _wrap_stage(model.sampler, "rollout_many", "stage.rollout_many")
    _wrap_stage(model, "_confidence", "stage.confidence")
    _wrap_stage(HP, "exec_input_atom_encoder_many", "sub.exec_input_atom_enc")
    _wrap_stage(HP, "prep_input_atom_encoder", "sub.prep_input_atom_enc")

    t1 = time.perf_counter()
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)
    stage_total_ms = (time.perf_counter() - t1) * 1000.0 / args.batch
    _restore()

    # 4. Inner trunk/conf op timing (with per-op sync for ranking)
    op_rec = collections.defaultdict(lambda: [0, 0.0])
    for obj, attr, label in [
        (TT, "fused_in_ln", "trimul.t1_in_ln"),
        (TT, "fused_in_ln_pairs", "trimul.t1_in_ln_pairs"),
        (TT, "fused_tail_ln", "trimul.t2_tail_ln"),
        (TT, "fused_tail_ln_cm", "trimul.t2_tail_ln_cm"),
        (TT, "fused_tail", "trimul.fused_tail"),
        (TT, "gin_moved", "trimul.gin_moved"),
        (TT, "gin_ragged", "trimul.gin_ragged"),
        (BR, "matmul", "bmm_res.matmul"),
        (TAS, "sdpa_tail", "triatt.sdpa_tail"),
        (PLN, "pair_ln_proj_hm", "pair_ln.proj_hm"),
        (PLN, "pair_ln", "pair_ln.ln"),
        (PWS, "pair_swiglu", "pair.swiglu"),
        (PWS, "pair_relu", "pair.relu"),
        (T, "_sdpa32_fused", "sdpa32_fused"),
        (model.sampler.dc, "pair", "diff.dc_pair"),
        (model.sampler.dc, "single_proj", "diff.dc_single_proj"),
        (model.sampler.dm, "_invariants", "diff.dm_invariants"),
        (model, "msa_embed", "trunk.msa_embed"),
    ]:
        _wrap_stage(obj, attr, label, bucket=op_rec)
    if getattr(model, "confidence_head", None) is not None:
        _wrap_stage(model.confidence_head, "_distance_bins", "conf.dist_bins", bucket=op_rec)
        _wrap_stage(model.confidence_head, "_z_embed_device", "conf.z_embed", bucket=op_rec)
    # Run ONLY 10 diffusion steps here so we do not break/slow trace capture too much
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=10, distogram=False)
    ttnn.synchronize_device(dev)
    _restore()

    # 5. Also time rollout_many step decomposition (steps=200 vs steps=20)
    roll_ms = {}
    for nsteps in (20, 200):
        # warm
        _ = openfold3_device_fold_many(model, hosts, sampling_steps=nsteps, distogram=False)
        ttnn.synchronize_device(dev)
        vals = []
        for _ in range(2):
            ttnn.synchronize_device(dev)
            s0 = time.perf_counter()
            _ = openfold3_device_fold_many(model, hosts, sampling_steps=nsteps, distogram=False)
            ttnn.synchronize_device(dev)
            vals.append((time.perf_counter() - s0) * 1000.0 / args.batch)
        roll_ms[nsteps] = min(vals)
    per_step_ms = (roll_ms[200] - roll_ms[20]) / 180.0
    diff_200_ms = per_step_ms * 200.0
    fixed_ms = roll_ms[200] - diff_200_ms

    # 6. Exact host-only prep timing (no device)
    t_h = time.perf_counter()
    for _ in range(2):
        _ = [openfold3_host_inputs(args.fixture, cfg, model_name="openfold3") for _ in range(1)]
    host_single_ms = (time.perf_counter() - t_h) * 1000.0 / 2.0

    def _fmt(d):
        return {
            k: {
                "calls": v[0],
                "calls_per_fold": round(v[0] / args.batch, 2),
                "ms_per_fold": round(v[1] / args.batch, 3),
                "us_per_call": round(v[1] * 1000.0 / max(1, v[0]), 1),
            }
            for k, v in sorted(d.items(), key=lambda kv: -kv[1][1])
        }

    out = {
        "batch": args.batch,
        "clean_total_ms_per_fold": [round(x, 3) for x in tot_ms],
        "clean_median_ms_per_fold": round(tot_ms[len(tot_ms) // 2], 3),
        "stage_wrapped_total_ms_per_fold": round(stage_total_ms, 3),
        "stages": _fmt(stage_rec),
        "ops_synced_10steps": _fmt(op_rec),
        "step_decomp": {
            "total_20_ms_f": round(roll_ms[20], 3),
            "total_200_ms_f": round(roll_ms[200], 3),
            "per_step_ms_f": round(per_step_ms, 4),
            "diff_200_steps_ms_f": round(diff_200_ms, 3),
            "non_step_fixed_ms_f": round(fixed_ms, 3),
        },
        "host_inputs_1_ms": round(host_single_ms, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"CLEAN MED={out[clean_median_ms_per_fold]:.2f} ms/f  all={out[clean_total_ms_per_fold]}")
    print(f"STEP DECOMP: per_step={per_step_ms:.4f} ms/f  200steps={diff_200_ms:.2f} ms/f  fixed={fixed_ms:.2f} ms/f")
    print("=== STAGES (coarse synced) ===")
    for k, d in out["stages"].items():
        print(f"  {k:28s} {d[ms_per_fold]:8.2f} ms/f  calls/f={d[calls_per_fold]:6.2f}  us/call={d[us_per_call]:9.1f}")
    print("=== OPS (synced, 10 diff steps) ===")
    for k, d in out["ops_synced_10steps"].items():
        print(f"  {k:28s} {d[ms_per_fold]:8.2f} ms/f  calls/f={d[calls_per_fold]:6.2f}  us/call={d[us_per_call]:9.1f}")


if __name__ == "__main__":
    main()
