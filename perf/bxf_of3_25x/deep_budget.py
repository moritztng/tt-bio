#!/usr/bin/env python3
"""Sharp B=6 stage + sub-op profiler for BXF-OF3-25X (uses real fold tensors, no dummies)."""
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
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts, openfold3_host_inputs, openfold3_device_fold_many

    cfg = dict(model="openfold3", fast=True, recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, write_pae=False, seed=101)
    _ensure_local_artifacts(cfg)
    st = _WorkerState("tenstorrent")
    st.load_model(cfg)
    model = st.model
    dev = model.device
    host = openfold3_host_inputs(args.fixture, cfg, model_name="openfold3")
    hosts = [host] * args.batch

    # Warmup (unsynced, populates program caches + traces)
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)

    # Unsynced baseline
    t0 = time.perf_counter()
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)
    unsync_ms = (time.perf_counter() - t0) * 1000.0 / args.batch

    # Synced instrumentation
    rec = collections.defaultdict(lambda: [0, 0.0])  # name -> [calls, ms_total]
    def _wrap_fn(obj, attr, label):
        orig = getattr(obj, attr)
        def wrapped(*a, **kw):
            ttnn.synchronize_device(dev)
            s = time.perf_counter()
            r = orig(*a, **kw)
            ttnn.synchronize_device(dev)
            rec[label][0] += 1
            rec[label][1] += (time.perf_counter() - s) * 1000.0
            return r
        setattr(obj, attr, wrapped)
        return orig

    # Core trunk kernels
    _wrap_fn(TT, "trimul_in_t1", "trimul_t1")
    _wrap_fn(TT, "trimul_out_t2", "trimul_t2")
    _wrap_fn(BR, "bmm_res", "bmm_res")
    _wrap_fn(TAS, "triatt_sdpa_tail", "triatt_sdpa_tail")
    _wrap_fn(PLN, "pair_ln_proj_hm", "pair_ln_proj_hm")
    _wrap_fn(PWS, "pair_swiglu", "pair_swiglu")
    _wrap_fn(T, "_sdpa32_fused", "sdpa32_fused")
    _wrap_fn(HP, "exec_input_atom_encoder_many", "exec_input_atom_encoder_many")
    _wrap_fn(HP, "prep_input_atom_encoder", "prep_input_atom_encoder")
    _wrap_fn(model.sampler.dc, "pair", "dc_pair")
    _wrap_fn(model.sampler.dm, "_invariants", "dm_invariants")
    _wrap_fn(model, "input_glue", "input_glue")
    _wrap_fn(model, "trunk", "trunk")
    _wrap_fn(model.sampler, "rollout_many", "rollout_many")
    _wrap_fn(model, "_confidence", "confidence")
    if model.confidence_head is not None:
        _wrap_fn(model.confidence_head, "_distance_bins", "conf_dist_bins")
        _wrap_fn(model.confidence_head, "_z_embed_device", "conf_z_embed")

    ttnn.synchronize_device(dev)
    t1 = time.perf_counter()
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)
    sync_ms = (time.perf_counter() - t1) * 1000.0 / args.batch

    out = {
        "batch": args.batch,
        "unsync_ms_per_fold": round(unsync_ms, 3),
        "sync_ms_per_fold": round(sync_ms, 3),
        "ops": {k: {"calls": v[0], "calls_per_fold": round(v[0]/args.batch, 2),
                    "ms_per_fold": round(v[1]/args.batch, 3),
                    "us_per_call": round(v[1]*1000.0/max(1, v[0]), 1)}
                for k, v in sorted(rec.items(), key=lambda kv: -kv[1][1])},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"UNSYNC={unsync_ms:.2f}ms/f SYNC={sync_ms:.2f}ms/f")
    for k, d in out["ops"].items():
        print(f"  {k:30s} {d[ms_per_fold]:7.2f} ms/f  calls/f={d[calls_per_fold]:7.1f}  us/call={d[us_per_call]:7.1f}")

if __name__ == "__main__":
    main()
