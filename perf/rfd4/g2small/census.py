#!/usr/bin/env python3
"""Fresh per-op census + eager vs traced pass timing of RFD4 trunk on Blackhole.

    TT_VISIBLE_DEVICES=<chip> PYTHONPATH=<tree> python perf/rfd4/g2small/census.py \
        --weights <rfd4 bundle> --n 128 --batch 32 --out <dir>/census_128_b32.json

Measures:
  1. Warm untimed eager single-pass time (median/min over --reps, AICLK + watts sampled during burst).
  2. Warm traced single-pass time (median/min over --reps, AICLK + watts sampled during burst).
  3. Synced per-op census of one pass (using opcensus.Census) with every fused-kernel counter.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402

from perf.rfd4.spdm.opcensus import Census, FAMILY  # noqa: E402

PASSES_PER_DESIGN = 180


def _burst_clk(clk):
    return {
        "aiclk": clk.summary(),
        "watts": {i: {"min": round(min(w), 1), "median": round(statistics.median(w), 1),
                      "max": round(max(w), 1)} for i, w in clk.power.items() if w},
    }


def _collect_stats():
    from tt_bio import trimul_tail as TT
    from tt_bio.rfd4 import attn_fused, gate_res_fused, pair_opm_fused, rope_qkv_fused, swiglu_fused
    return {
        "t1": list(TT.T1_STATS), "t1_why": dict(TT.T1_WHY),
        "t2": list(TT.T2_STATS), "t2_why": dict(TT.T2_WHY),
        "t2cm": list(TT.T2CM_STATS), "t2cm_why": dict(TT.T2CM_WHY),
        "attn_fused": dict(attn_fused.STATS),
        "swiglu_fused": dict(swiglu_fused.STATS),
        "gate_res_fused": dict(gate_res_fused.STATS),
        "rope_qkv_fused": dict(rope_qkv_fused.STATS),
        "pair_opm_fused": dict(pair_opm_fused.STATS),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--reps", type=int, default=12)
    a = ap.parse_args()

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import network as N
    from tt_bio.rfd4 import trunk as TR

    dev = T.get_device(trace="rfd4")
    state, config = N.load_checkpoint(a.weights)
    cfg = config["nn"]
    trunk = TR.Trunk(T.WeightScope({k: v.float() for k, v in N._sub(state, "nn.").items()}),
                     TR.compute_kernel_config(), nlayers=cfg["nlayers"], n_heads=cfg["nheads"],
                     every_n=cfg["update_pair_repr_every_n"], residual_dtype=ttnn.float32)

    n, b = a.n, a.batch
    tok, pair, dc = cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    g = torch.Generator().manual_seed(0)
    s0, z0 = torch.randn(b, n, tok, generator=g), torch.randn(b, n, n, pair, generator=g)
    c0 = torch.randn(b, n, dc, generator=g)
    up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    masks = TR.trunk_masks(torch.ones(b, n), dev, residual_dtype=ttnn.float32)
    s, z, cond = up(s0, ttnn.float32), up(z0, trunk.pair_residual_dtype), up(c0, ttnn.bfloat16)
    sync = lambda: ttnn.synchronize_device(dev)  # noqa: E731

    def free(ts):
        for t in ts:
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)

    def run_one():
        return trunk.run_pass(ttnn.clone(s), ttnn.clone(z), cond, masks)

    with T.lever_scope(trunk._levers):
        # Warmup / compile
        for _ in range(2):
            free(run_one())
        sync()

        # 1. Warm eager burst
        eager_ms = []
        with clocksample.during(period=0.1) as clk_eager:
            for _ in range(a.reps):
                t = time.perf_counter()
                out = run_one()
                sync()
                eager_ms.append(1e3 * (time.perf_counter() - t))
                free(out)

        # 2. Warm traced burst
        tid, tres = T.capture_trace(dev, run_one)
        sync()
        traced_ms = []
        with clocksample.during(period=0.1) as clk_traced:
            for _ in range(a.reps):
                t = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                traced_ms.append(1e3 * (time.perf_counter() - t))
        ttnn.release_trace(dev, tid)
        free(tres)
        sync()

        # 3. Synced per-op census of one pass
        stats_before = _collect_stats()
        census = Census(dev)
        census.install(sorted(FAMILY))
        with clocksample.during(period=0.2) as clk_cen:
            census.active = True
            out = run_one()
            census.active = False
        census.remove()
        free(out)
        stats_after = _collect_stats()

    rows = {k: {**v, "ms": round(v["ms"], 3), "gb": round(v["bytes"] / 1e9, 3),
                "s_per_design": round(PASSES_PER_DESIGN * v["ms"] / 1e3 / b, 4),
                "family": FAMILY.get(k.split(":")[0], "other")}
            for k, v in census.rows.items()}
    tot_ms = sum(r["ms"] for r in rows.values())
    fam = collections.defaultdict(lambda: {"n": 0, "ms": 0.0, "gb": 0.0})
    for r in rows.values():
        f = fam[r["family"]]
        f["n"] += r["n"]
        f["ms"] += r["ms"]
        f["gb"] += r["gb"]

    em, tm = statistics.median(eager_ms), statistics.median(traced_ms)
    out_doc = {
        "n": n, "batch": b, "reps": a.reps, "nlayers": cfg["nlayers"],
        "levers": sorted(trunk._levers),
        "load": round(os.getloadavg()[0], 2),
        "eager_pass_ms_median": round(em, 3),
        "eager_pass_ms_min": round(min(eager_ms), 3),
        "eager_trunk_s_per_design": round(PASSES_PER_DESIGN * em / 1e3 / b, 4),
        "eager_clk": _burst_clk(clk_eager),
        "traced_pass_ms_median": round(tm, 3),
        "traced_pass_ms_min": round(min(traced_ms), 3),
        "traced_trunk_s_per_design": round(PASSES_PER_DESIGN * tm / 1e3 / b, 4),
        "trace_speedup": round(em / tm, 4),
        "traced_clk": _burst_clk(clk_traced),
        "census_total_ms": round(tot_ms, 3),
        "census_s_per_design": round(PASSES_PER_DESIGN * tot_ms / 1e3 / b, 4),
        "census_overshoot": round(tot_ms / em, 3),
        "census_clk": _burst_clk(clk_cen),
        "stats_before": stats_before,
        "stats_after": stats_after,
        "by_family": {k: {"n": v["n"], "ms": round(v["ms"], 3),
                          "s_per_design": round(PASSES_PER_DESIGN * v["ms"] / 1e3 / b, 4),
                          "gb": round(v["gb"], 3),
                          "share_pct": round(100 * v["ms"] / tot_ms, 1) if tot_ms else 0.0}
                      for k, v in sorted(fam.items(), key=lambda kv: -kv[1]["ms"])},
        "ops": dict(sorted(rows.items(), key=lambda kv: -kv[1]["ms"])),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out_doc, indent=1))
    print(f"[census n={n} b={b}] eager={em:.2f}ms ({out_doc['eager_trunk_s_per_design']:.3f}s/d) "
          f"traced={tm:.2f}ms ({out_doc['traced_trunk_s_per_design']:.3f}s/d, {em/tm:.3f}x) "
          f"synced={tot_ms:.1f}ms ({out_doc['census_overshoot']:.2f}x)", flush=True)
    for k, r in list(out_doc["ops"].items())[:15]:
        print(f"  {r['ms']:7.2f}ms ({r['s_per_design']:.3f}s/d, {r['n']:3d}x) {k}", flush=True)


if __name__ == "__main__":
    main()
