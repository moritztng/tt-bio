#!/usr/bin/env python3
"""Token-DiT SDPA at the served B=8 512-token shape, bfp8 bias (dit_bias8): dit_qmix and dit_q128 against BH normal.

dit_kv_res, dit_mask_mcast, dit_mask_chain and dit_mask_dest are in other models' Blackhole sets (OpenDDE,
Protenix) but not in boltz2.BH_LEVERS_NORMAL. Each arm is BH normal plus that lever; every arm's output is compared
with the base arm's by torch.equal, and the arms are timed interleaved by trace replay, AICLK polled during.

Original docstring of the probe this was copied from:
Token-DiT SDPA at the served B=8 512-token shape with the pair bias in bf16 vs bfp8.

The bias is the single largest DRAM stream in a B=8 diffusion step (24 calls x 67.1 MB = 1.61 GB,
3.70 ms of a 435 GB/s roof against 6.53 ms measured), and it is a rollout invariant staged once per
fold, so its storage format is free to choose. This prices the format change and measures what it
costs in attention output against a float64 reference of the same inputs.

Arms are interleaved (A B B A ...) and every arm is timed synced, with AICLK polled during the loop.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--reps", type=int, default=24, help="calls captured in one trace")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--arms", default="base,dit_qmix,dit_q128")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2 as B2

    dev = T.get_device()
    B, N, H, DH = a.batch, a.tokens, a.heads, a.head_dim
    scale = DH ** -0.5
    torch.manual_seed(0)
    qkv_t = (torch.randn(B, 1, N, 3 * H * DH) * 0.35).to(torch.bfloat16)
    bias_t = (torch.randn(B, H, N, N) * 1.8).to(torch.bfloat16)
    qkv = ttnn.from_torch(qkv_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                          memory_config=ttnn.L1_MEMORY_CONFIG)
    mask = ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)

    arms = {name: frozenset() if name == "base" else frozenset(name.split("+")) for name in a.arms.split(",")}
    for name, extra in arms.items():
        assert not (extra & B2.BH_LEVERS_NORMAL), f"{name} is already in BH normal"
        assert extra <= set(T.LEVERS), f"{name}: unknown lever"
    out = dict(
        machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        shape=dict(B=B, N=N, H=H, DH=DH), arms={k: sorted(v) for k, v in arms.items()},
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    def call():
        return T._sdpa32_fused(qkv, mask, scale, H, out_dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)

    cores = dev.compute_with_storage_grid_size().x * dev.compute_with_storage_grid_size().y
    plans = {}
    for name, extra in arms.items():
        with T.lever_scope(B2.BH_LEVERS_NORMAL | extra):
            qc, kc, grid, boxes = T._sdpa32_chunks(dev, B, H, N)
            plans[name] = dict(q_chunk=qc, k_chunk=kc, grid=list(grid), cores=cores,
                               boxes=None if boxes is None else len(boxes),
                               busiest_rows=None if boxes is None else qc * max(
                                   (b1 - b0) * (h1 - h0) * (q1 - q0) for b0, b1, h0, h1, q0, q1 in boxes))
    out["plans"] = plans
    print("PLANS", json.dumps(plans), flush=True)

    # Warm each arm eagerly (JIT + program cache), keep its output, then capture `reps` calls as one trace.
    kept, traces = {}, {}
    for name, extra in arms.items():
        with T.lever_scope(B2.BH_LEVERS_NORMAL | extra):
            assert all(T.lever(x) for x in extra), f"{name} did not take"
            o = call(); ttnn.synchronize_device(dev)
            kept[name] = ttnn.to_torch(o); ttnn.deallocate(o)
            o = call(); ttnn.deallocate(o); ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(a.reps):
                o = call(); ttnn.deallocate(o)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            traces[name] = tid
    out["bit_identical_to_base"] = {n: bool(torch.equal(kept[n], kept["base"])) for n in arms}
    out["max_abs_vs_base"] = {n: float((kept[n].float() - kept["base"].float()).abs().max()) for n in arms}
    flush()
    print("PARITY", json.dumps(out["bit_identical_to_base"]), flush=True)

    names = list(arms)
    legs = []
    with during(period=0.5) as clk:
        for r in range(a.rounds):
            for name in (names if r % 2 == 0 else names[::-1]):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, traces[name], cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                legs.append((name, 1e3 * (time.perf_counter() - t0) / a.reps))
    for tid in traces.values():
        ttnn.release_trace(dev, tid)
    out["clock_line"] = clk.line()
    out["legs"] = [[n, round(ms, 4)] for n, ms in legs]
    med = {n: statistics.median(ms for nm, ms in legs if nm == n) for n in names}
    out["ms_per_call"] = {n: round(v, 4) for n, v in med.items()}
    out["delta_ms_per_call_vs_base"] = {n: round(med[n] - med["base"], 4) for n in names}
    out["delta_s_per_fold_vs_base"] = {n: round(24 * 200 * (med[n] - med["base"]) / B / 1e3, 4) for n in names}
    out["loadavg"] = round(os.getloadavg()[0], 2)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print("TIMING", json.dumps({k: out[k] for k in ("ms_per_call", "delta_s_per_fold_vs_base", "clock_line")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
