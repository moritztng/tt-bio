#!/usr/bin/env python3
"""Bit-exact Wormhole bmm_res tri_in (ta=True, tb=False) & tri_out (ta=False, tb=True) sweep
matching OpenDDE v2 (c=512) and Mol-1 (c=320, 448) ACTUAL census path: bf16 in -> bfp8 out."""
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


def _cands(ta: bool, tb: bool):
    if not ta and tb:
        return [
            ("base_ts8", {"tail_split": 8}),
            ("cur_wide", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4, "a_pace": 16}),
            ("b8_bp8_ap16", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16}),
            ("b8_bp16_ap32", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 32}),
            ("b8_ts4_od4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4, "a_pace": 16, "out_depth": 4}),
            ("b8_ts2_od4", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16, "out_depth": 4}),
            ("b6_ts4_ob", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16, "out_depth": 4, "out_batch": True}),
            ("b8_ad4_od4", {"b_split_cols": 8, "tail_split": 8, "a_depth": 4, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16, "out_depth": 4}),
        ]
    # tri_in (ta=True, tb=False)
    return [
        ("base_ts8", {"tail_split": 8}),
        ("base_ts4", {"tail_split": 4}),
        ("base_ts2", {"tail_split": 2}),
        ("base_ra", {"tail_split": 8, "res_a": True}),
        ("b8_ad2", {"b_split_cols": 8, "tail_split": 8, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
        ("b8_ad4_tr4", {"b_split_cols": 8, "tail_split": 8, "a_depth": 4, "ta_rows": 4, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4, "a_pace": 16}),
        ("b8_ad8_tr4_bk", {"b_split_cols": 8, "tail_split": 4, "a_depth": 8, "ta_rows": 4, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16, "out_depth": 4, "out_batch": True}),
        ("b8_ad8_tr8_bk", {"b_split_cols": 8, "tail_split": 4, "a_depth": 8, "ta_rows": 8, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16, "out_depth": 4, "out_batch": True}),
        ("b8_ad16_tr8_bk", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "ta_rows": 8, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 16, "a_pace": 32, "out_depth": 4, "out_batch": True}),
        ("b8_ad16_tr8_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 16, "ta_rows": 8, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16, "out_depth": 4, "out_batch": True}),
        ("b8_ad8_tr4_nobk", {"b_split_cols": 8, "tail_split": 8, "a_depth": 8, "ta_rows": 4, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16, "out_depth": 4}),
        ("b8_ts4_af_db", {"b_split_cols": 8, "tail_split": 4, "a_depth": 4, "ta_rows": 4, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16}),
        ("b8_ad8_tr8_rrot", {"b_split_cols": 8, "tail_split": 4, "a_depth": 8, "ta_rows": 8, "a_bulk": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16, "out_depth": 4, "out_batch": True}),
        ("b8_ad16_tr8_b8p", {"b_split_cols": 8, "tail_split": 8, "a_depth": 16, "ta_rows": 8, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 16, "a_pace": 32, "out_depth": 4}),
        ("b6_ad8_tr4_bk", {"b_split_cols": 6, "tail_split": 4, "a_depth": 8, "ta_rows": 4, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16, "out_depth": 4}),
        ("b4_ad8_tr4_bk", {"b_split_cols": 4, "tail_split": 4, "a_depth": 8, "ta_rows": 4, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16, "out_depth": 4}),
        ("b8_ad8_tr8_arot", {"b_split_cols": 8, "tail_split": 4, "a_depth": 8, "ta_rows": 8, "a_bulk": True, "row_rot": False, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True, "b_pace": 8, "a_pace": 16, "out_depth": 4, "out_batch": True, "a_rot": True}),
    ]


def _sweep(dev, C, ckc, out_dtype):
    M = K = 512
    gen = torch.Generator().manual_seed(101 + C)
    a_h = (torch.randn((1, C, M, K), generator=gen) * 0.25).to(torch.bfloat16)
    b_h = (torch.randn((1, C, K, M), generator=gen) * 0.25).to(torch.bfloat16)
    a_tt = ttnn.from_torch(a_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b_tt = ttnn.from_torch(b_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    all_res = []
    for ta, tb in ((True, False), (False, True)):
        ref_tt = BR.matmul(a_tt, b_tt, transpose_a=ta, transpose_b=tb,
                           compute_kernel_config=ckc, out_dtype=out_dtype, tail_split=8)
        ttnn.synchronize_device(dev)
        ref = ttnn.to_torch(ref_tt).float()
        ttnn.deallocate(ref_tt)
        best = None
        for name, kw in _cands(ta, tb):
            try:
                out_tt = BR.matmul(a_tt, b_tt, transpose_a=ta, transpose_b=tb,
                                   compute_kernel_config=ckc, out_dtype=out_dtype, **kw)
                if out_tt is None:
                    continue
                ttnn.synchronize_device(dev)
                got = ttnn.to_torch(out_tt).float()
                ttnn.deallocate(out_tt)
                max_abs = float((got - ref).abs().max().item())
                if max_abs > 0.0:
                    print(f"NONEXACT C={C} ta={ta} {name}: max_abs={max_abs}", flush=True)
                    continue
                ms = _bench(dev, lambda kw=kw: BR.matmul(
                    a_tt, b_tt, transpose_a=ta, transpose_b=tb,
                    compute_kernel_config=ckc, out_dtype=out_dtype, **kw))
                rec = {"C": C, "ta": ta, "tb": tb, "out": str(out_dtype), "cfg": name, "ms": round(ms, 4), "kw": kw}
                all_res.append(rec)
                print("BMM", json.dumps(rec), flush=True)
                if best is None or ms < best["ms"]:
                    best = rec
            except Exception as e:
                print(f"ERR C={C} ta={ta} {name}: {str(e)[:120]}", flush=True)
        if best:
            print("BEST", json.dumps(best), flush=True)
    ttnn.deallocate(a_tt)
    ttnn.deallocate(b_tt)
    return all_res


def main():
    dev = T.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False,
    )
    res = []
    for C in (320, 448, 512):
        res.extend(_sweep(dev, C, ckc, ttnn.bfloat8_b))
    Path("wh_triin_sweep.json").write_text(json.dumps(res, indent=2))
    print("TRIIN_SWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
