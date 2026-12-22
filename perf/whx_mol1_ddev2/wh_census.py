#!/usr/bin/env python3
"""1-fold Wormhole op & stage census for Mol-1 and OpenDDE v2 using ~/spd-data."""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--chip", required=True, type=int)
    ap.add_argument("--model", required=True, choices=("mol1", "opendde-v2"))
    ap.add_argument("--input", default="9TH6_512")
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default=None, help="Optional TT_BIO_LEVERS spec, e.g. +trimul_t1_c512")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--sync-ops", action="store_true", help="Per-op device sync (slower, attributes GPU ms)")
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    os.environ["TT_VISIBLE_DEVICES"] = str(a.chip)
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers

    import ttnn
    from tt_bio import bmm_res, tenstorrent as T, protenix as P
    from tt_bio import worker as W
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio import trimul_tail, pair_swiglu_ws, triatt_sdpa_tail, opm_prologue, opm_fused

    yaml_path = a.data / "inputs" / f"{a.input}.yaml"
    msa_dir = a.data / "msa"
    from tt_bio import main as M

    captured = {}

    class _Stop(Exception):
        pass

    def _grab(*args, **kw):
        captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop()

    M._dispatch_run = _grab
    M._dispatch_to_controller = _grab
    argv = [
        "predict", str(yaml_path), "--model", a.model,
        "--diffusion_samples", str(a.samples),
        "--accelerator", "tenstorrent", "--output_format", "cif",
        "--msa_dir", str(msa_dir), "--msa_cache_only",
        "--out_dir", str(a.out / "cli"),
    ]
    if a.fast:
        argv.append("--fast")
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    job_cfg = dict(captured["payload"]["config"])
    W._ensure_local_artifacts(job_cfg)
    job_cfg["seed"] = a.seed
    job_cfg["write_coords"] = False
    job_cfg["fast"] = a.fast
    state = W._WorkerState("tenstorrent")
    W.protenix_open(job_cfg)
    state.load_model(job_cfg)
    state.bind_run("census", job_cfg)
    model = state.model
    pm = model._protenix if hasattr(model, "_protenix") else model
    dev = model.dev

    def sync():
        ttnn.synchronize_device(dev)

    # Cold warmup fold
    t_c0 = time.perf_counter()
    state.predict_one(yaml_path, job_cfg)
    sync()
    cold_s = time.perf_counter() - t_c0

    # Hook stages (coarse, low overhead) and optional per-op synced timers
    stage_ms = collections.defaultdict(float)
    stage_n = collections.Counter()
    op_ms = collections.defaultdict(float)
    op_n = collections.Counter()
    bmm_ms = collections.defaultdict(float)
    bmm_n = collections.Counter()

    def wrap(obj, name, label, bucket_ms, bucket_n, do_sync):
        if obj is None or not hasattr(obj, name):
            return
        orig = getattr(obj, name)
        def wrapped(*args, **kw):
            if do_sync:
                sync()
            t0 = time.perf_counter()
            r = orig(*args, **kw)
            if do_sync:
                sync()
            bucket_ms[label] += (time.perf_counter() - t0) * 1000.0
            bucket_n[label] += 1
            return r
        setattr(obj, name, wrapped)

    # Always sync at stage boundaries (tiny count -> accurate wall split)
    if hasattr(model, "_residue_trunk"):
        wrap(model, "_residue_trunk", "stage_residue_trunk", stage_ms, stage_n, True)
    if hasattr(model, "expand_and_refine"):
        wrap(model, "expand_and_refine", "stage_expand_refine", stage_ms, stage_n, True)
    wrap(pm, "_diffusion_pair_cond", "stage_diff_pair_cond", stage_ms, stage_n, True)
    wrap(pm.trunk, "_msa", "stage_trunk_msa", stage_ms, stage_n, True)
    wrap(pm, "_confidences", "stage_confidence", stage_ms, stage_n, True)
    wrap(pm.diffusion, "rollout_device", "stage_diff_rollout_dev", stage_ms, stage_n, True)
    wrap(pm.diffusion, "denoise", "stage_diff_denoise", stage_ms, stage_n, True)
    wrap(P, "edm_sample", "stage_edm_sample", stage_ms, stage_n, True)
    wrap(pm.diffusion, "_dit_block_biases", "stage_dit_biases", stage_ms, stage_n, True)

    if a.sync_ops:
        for cls_obj, name, label in (
            (T.TriangleMultiplication, "__call__", "trimul"),
            (T.TriangleAttention, "__call__", "triatt"),
            (T.AttentionPairBias, "__call__", "apb"),
            (T.OuterProductMean, "__call__", "opm"),
            (T.PairWeightedAveraging, "__call__", "pwa"),
            (T.Transition, "__call__", "transition"),
            (T.AdaLN, "__call__", "adaln"),
            (T.ConditionedTransitionBlock, "__call__", "ctb"),
            (trimul_tail, "t1_fused", "trimul_t1_fused"),
            (trimul_tail, "t1_fused_wstream", "trimul_t1_wstream"),
            (trimul_tail, "fused_tail_ln", "trimul_t2_ln"),
            (trimul_tail, "fused_tail_ln_cm", "trimul_t2_cm"),
            (triatt_sdpa_tail, "run", "triatt_sdpa_tail"),
            (pair_swiglu_ws, "run", "pair_swiglu_ws"),
            (opm_prologue, "run", "opm_prologue"),
            (opm_fused, "outer_product_mean_chunked", "opm_fused_chunked"),
        ):
            wrap(cls_obj, name, label, op_ms, op_n, True)
        orig_bmm = bmm_res.matmul
        def w_bmm(x, y, *args, **kw):
            sa = tuple(int(d) for d in x.shape)
            ta = int(bool(kw.get("transpose_a", False)))
            tb = int(bool(kw.get("transpose_b", False)))
            idt = str(x.dtype).split(".")[-1]
            odt = str(kw.get("out_dtype", ttnn.bfloat16)).split(".")[-1]
            sync()
            t0 = time.perf_counter()
            r = orig_bmm(x, y, *args, **kw)
            sync()
            k = f"{sa}|{idt}->{odt}|ta={ta},tb={tb}"
            bmm_ms[k] += (time.perf_counter() - t0) * 1000.0
            bmm_n[k] += 1
            return r
        bmm_res.matmul = w_bmm

    job_cfg["seed"] = a.seed + 1
    t0 = time.perf_counter()
    state.predict_one(yaml_path, job_cfg)
    sync()
    warm_s = time.perf_counter() - t0

    res = {
        "model": a.model,
        "input": a.input,
        "fast": a.fast,
        "levers": sorted(getattr(model, "_levers", []) or []),
        "sync_ops": a.sync_ops,
        "cold_s": round(cold_s, 3),
        "warm_s": round(warm_s, 3),
        "stages": [
            {"stage": k, "calls": stage_n[k], "total_s": round(v / 1000.0, 3), "avg_ms": round(v / stage_n[k], 2)}
            for k, v in sorted(stage_ms.items(), key=lambda kv: -kv[1])
        ],
        "ops": [
            {"op": k, "calls": op_n[k], "total_s": round(v / 1000.0, 3), "avg_ms": round(v / op_n[k], 2)}
            for k, v in sorted(op_ms.items(), key=lambda kv: -kv[1])
        ],
        "bmm_res": [
            {"key": k, "calls": bmm_n[k], "total_s": round(v / 1000.0, 3), "avg_ms": round(v / bmm_n[k], 3)}
            for k, v in sorted(bmm_ms.items(), key=lambda kv: -kv[1])
        ],
        "trimul_t1_stats": list(getattr(trimul_tail, "T1_STATS", []) or []),
        "trimul_t1_rejects": {f"{k[0]}|{k[1]}": v for k, v in (getattr(trimul_tail, "REJECTS", {}) or {}).items()},
        "trimul_t1_reach": list(getattr(trimul_tail, "T1_REACH", []) or []),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "census.json").write_text(json.dumps(res, indent=2) + "\n")
    print("CENSUS_DONE " + json.dumps({
        "model": a.model, "fast": a.fast, "cold_s": res["cold_s"], "warm_s": res["warm_s"],
        "t1_stats": res["trimul_t1_stats"],
    }), flush=True)
    for k, v in sorted(res["trimul_t1_rejects"].items(), key=lambda kv: -kv[1])[:20]:
        print("REJECT " + json.dumps({"key": k, "n": v}), flush=True)
    for row in res["stages"]:
        print("STAGE " + json.dumps(row), flush=True)
    for row in res["ops"][:20]:
        print("OP " + json.dumps(row), flush=True)
    for row in res["bmm_res"][:15]:
        print("BMM " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
