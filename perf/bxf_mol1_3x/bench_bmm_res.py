#!/usr/bin/env python3
"""Baseline synced microbench of bmm_res.matmul for Mol-1 512 bfp8 shapes."""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    import torch
    import ttnn
    from tt_bio import bmm_res
    from tt_bio.tenstorrent import get_device

    dev = get_device()
    shapes = [(1, 320, 512, 512), (1, 448, 512, 512)]
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=True)
    results = []
    for (B, C, M, K) in shapes:
        for ta, tb, label in [(False, True, "tri_out"), (True, False, "tri_in")]:
            torch.manual_seed(0)
            a_h = torch.randn(B, C, M, K, dtype=torch.bfloat16)
            b_h = torch.randn(B, C, M, K, dtype=torch.bfloat16)
            a_t = ttnn.from_torch(a_h, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b)
            b_t = ttnn.from_torch(b_h, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b)
            # warmup
            o = bmm_res.matmul(a_t, b_t, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb)
            if o is None:
                print(json.dumps({"shape": [B, C, M, K], "op": label, "bmm_res": "DECLINED"}), flush=True)
                results.append({"shape": [B, C, M, K], "op": label, "bmm_res": "DECLINED"})
                ttnn.deallocate(a_t); ttnn.deallocate(b_t)
                continue
            ttnn.deallocate(o)
            for _ in range(3):
                o = bmm_res.matmul(a_t, b_t, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb)
                ttnn.deallocate(o)
            ttnn.synchronize_device(dev)
            ts = []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                o = bmm_res.matmul(a_t, b_t, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
                ttnn.deallocate(o)
            # Compare against ttnn.matmul default
            for _ in range(3):
                o = ttnn.matmul(a_t, b_t, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb)
                ttnn.deallocate(o)
            ttnn.synchronize_device(dev)
            ts_tt = []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                o = ttnn.matmul(a_t, b_t, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb)
                ttnn.synchronize_device(dev)
                ts_tt.append((time.perf_counter() - t0) * 1000.0)
                ttnn.deallocate(o)
            ttnn.deallocate(a_t)
            ttnn.deallocate(b_t)
            calls = 240 if C == 320 else 80
            rec = {
                "shape": [B, C, M, K], "op": label, "calls_per_fold": calls,
                "bmm_res_ms": round(statistics.median(ts), 4),
                "ttnn_mm_ms": round(statistics.median(ts_tt), 4),
                "bmm_res_s_per_fold": round(statistics.median(ts) * calls / 1000.0, 4),
                "ttnn_mm_s_per_fold": round(statistics.median(ts_tt) * calls / 1000.0, 4),
            }
            print(json.dumps(rec), flush=True)
            results.append(rec)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
