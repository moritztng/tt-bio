#!/usr/bin/env python3
"""Profile H2D / D2H / to_torch transfer paths in sample_lanes (the 0.037-0.054 s/fold CQ-0 bubble)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "other512"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)

    import ttnn
    import tt_bio.tenstorrent as T

    dev = T.get_device(trace="diffusion")
    r_f32 = torch.randn(8, 4480, 3, dtype=torch.float32)
    r_bf16 = r_f32.to(torch.bfloat16).contiguous()
    times_f32 = torch.full((8,), 1.5, dtype=torch.float32)

    in_r_rm = ttnn.from_torch(r_bf16, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    in_r_tile = ttnn.from_torch(r_f32, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    in_t_tile = ttnn.from_torch(times_f32, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    out_tile = ttnn.from_torch(r_f32, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    out_rm = ttnn.from_torch(r_bf16, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=dev)

    def bench(name, fn, reps=100):
        for _ in range(10):
            fn()
        ttnn.synchronize_device(dev)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t0) * 1e3)
        return dict(med_ms=round(statistics.median(ts), 4), p90_ms=round(sorted(ts)[int(0.9 * len(ts))], 4))

    res = {}
    res["h2d_rm_current"] = bench("h2d_rm_current", lambda: ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(r_f32.float().to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16), in_r_rm))
    res["h2d_rm_pre_bf16"] = bench("h2d_rm_pre_bf16", lambda: ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(r_bf16, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16), in_r_rm))
    host_rm_cached = ttnn.from_torch(r_bf16, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
    res["h2d_rm_cached_host"] = bench("h2d_rm_cached_host", lambda: ttnn.copy_host_to_device_tensor(host_rm_cached, in_r_rm))
    res["h2d_tile"] = bench("h2d_tile", lambda: ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(r_f32, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), in_r_tile))
    res["h2d_times"] = bench("h2d_times", lambda: ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(times_f32, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), in_t_tile))
    def d2h_nb(t):
        h = ttnn.from_device(t, blocking=False)
        ev = ttnn.record_event(dev)
        ttnn.event_synchronize(ev)
        return h

    res["d2h_tile_nonblock"] = bench("d2h_tile_nonblock", lambda: d2h_nb(out_tile))
    res["d2h_rm_nonblock"] = bench("d2h_rm_nonblock", lambda: d2h_nb(out_rm))
    h_tile = ttnn.from_device(out_tile, blocking=True)
    h_rm = ttnn.from_device(out_rm, blocking=True)
    res["totorch_tile"] = bench("totorch_tile", lambda: torch.Tensor(ttnn.to_torch(h_tile)).to(torch.float32))
    res["totorch_rm"] = bench("totorch_rm", lambda: torch.Tensor(ttnn.to_torch(h_rm)).to(torch.float32))
    res["cast_bf16_only"] = bench("cast_bf16_only", lambda: r_f32.to(torch.bfloat16))
    res["from_torch_rm_host_only"] = bench("from_torch_rm_host_only", lambda: ttnn.from_torch(r_bf16, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16))

    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
