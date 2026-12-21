#!/usr/bin/env python3
"""Bit-exact Wormhole bmm_res split-B sweep for Mol-1 (c=320, 448) and OpenDDE v2 (c=512).
Verifies max_abs == 0.0 vs stock tail_split=8 before timing (20 warm reps, synced).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from tt_bio import bmm_res as BR, tenstorrent as T


def _bench(dev, fn, warm=3, reps=15):
    for _ in range(warm):
        o = fn()
        ttnn.synchronize_device(dev)
        ttnn.deallocate(o)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        o = fn()
        ttnn.synchronize_device(dev)
        ts.append((time.perf_counter() - t0) * 1000.0)
        ttnn.deallocate(o)
    ts.sort()
    return ts[len(ts) // 2]


def _sweep_shape(dev, B, C, M, K, dtype, ckc):
    results = []
    gen = torch.Generator().manual_seed(101 + C + M)
    a_h = (torch.randn((B, C, M, K), generator=gen) * 0.25).to(torch.bfloat16)
    b_h = (torch.randn((B, C, K, M), generator=gen) * 0.25).to(torch.bfloat16)
    a_tt = ttnn.from_torch(a_h, dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b_tt = ttnn.from_torch(b_h, dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    cands = [
        ("base_ts8", {"tail_split": 8}),
        ("b8_m2n2", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True}),
        ("b8_m2n2_b0", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
        ("b8_m2n2_p4", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4, "a_pace": 16}),
        ("b8_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
        ("b4_m2n2", {"b_split_cols": 4, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
        ("br8_m2n2", {"b_split_rows": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
        ("b8_ad4", {"b_split_cols": 8, "tail_split": 8, "a_depth": 4, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
        ("b8_wtrid", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "w_trid": True}),
    ]

    for ta, tb in ((False, True), (True, False), (True, True)):
        ref_tt = BR.matmul(a_tt, b_tt, transpose_a=ta, transpose_b=tb,
                           compute_kernel_config=ckc, tail_split=8)
        ttnn.synchronize_device(dev)
        if ref_tt is None:
            print(f"SKIP {(B, C, M, K)} {dtype} ta={ta} tb={tb}: base returned None", flush=True)
            continue
        ref = ttnn.to_torch(ref_tt).float()
        ttnn.deallocate(ref_tt)

        best = None
        for name, kw in cands:
            try:
                out_tt = BR.matmul(a_tt, b_tt, transpose_a=ta, transpose_b=tb,
                                   compute_kernel_config=ckc, **kw)
                if out_tt is None:
                    continue
                ttnn.synchronize_device(dev)
                got = ttnn.to_torch(out_tt).float()
                ttnn.deallocate(out_tt)
                max_abs = float((got - ref).abs().max().item())
                if max_abs != 0.0:
                    print(f"NONEXACT {(B,C,M,K)} {dtype} ta={ta} {name}: max_abs={max_abs}", flush=True)
                    continue
                ms = _bench(dev, lambda kw=kw: BR.matmul(
                    a_tt, b_tt, transpose_a=ta, transpose_b=tb,
                    compute_kernel_config=ckc, **kw))
                rec = {"shape": [B, C, M, K], "dtype": str(dtype), "ta": ta, "tb": tb,
                       "cfg": name, "kw": kw, "ms": round(ms, 4), "max_abs": max_abs}
                results.append(rec)
                print("BMM", json.dumps(rec), flush=True)
                if best is None or ms < best["ms"]:
                    best = rec
            except Exception as e:
                print(f"ERR {(B,C,M,K)} {dtype} ta={ta} {name}: {str(e)[:120]}", flush=True)
        if best:
            print("BEST", json.dumps(best), flush=True)

    ttnn.deallocate(a_tt)
    ttnn.deallocate(b_tt)
    return results


def main():
    dev = T.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False,
    )
    all_res = []
    for C in (320, 448, 512):
        for dt in (ttnn.bfloat8_b, ttnn.bfloat16):
            all_res.extend(_sweep_shape(dev, 1, C, 512, 512, dt, ckc))
    Path("wh_bmm_res_sweep.json").write_text(json.dumps(all_res, indent=2))
    print("SWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
