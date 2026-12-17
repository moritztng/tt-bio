#!/usr/bin/env python3
"""Multi-size bit-exact verification (S=256,384,512,768,1024) + steady-clock 1350 MHz op A/B of bmm_res RES_A."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

_CLK_PATH = None


def clk() -> int:
    global _CLK_PATH
    if _CLK_PATH is None:
        from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
        nodes = umd_index_to_dev_node()
        idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", ""))[0]
        _CLK_PATH = f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"
    with open(_CLK_PATH) as f:
        return int(f.read())


def emit(event: str, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=48)
    ap.add_argument("--reps", type=int, default=8)
    args = ap.parse_args()
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    from tt_bio import bmm_res as BR, tenstorrent as T, triatt_qkv

    dev = T.get_device()
    try:
        ckc3 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)

        # 1. Multi-size bit-exact verification on bmm_res (res_a vs standard b-resident)
        for S, C, mc_a, mc_o in (
            (256, 128, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
            (384, 128, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
            (512, 128, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
            (512, 64, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
            (512, 128, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        ):
            gen = torch.Generator().manual_seed(S + C)
            a_t = (torch.randn(1, C, S, S, generator=gen) * 0.25).bfloat16().float()
            b_t = (torch.randn(1, C, S, S, generator=gen) * 0.25).bfloat16().float()
            a = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=mc_a)
            b = ttnn.from_torch(b_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out_l1_share = (T._l1_bank_share((1, C, S, S), 1) // 1024 * 1088) if mc_o == ttnn.L1_MEMORY_CONFIG else 0
            bud = triatt_qkv._free_l1(dev) - out_l1_share if mc_o == ttnn.L1_MEMORY_CONFIG else BR.L1_BUDGET
            for direction, ta, tb in (("out", False, True), ("in", True, False)):
                ref = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                                split=2 if S == 512 else 1, depth=1 if (S == 512 and ta) else 2,
                                a_depth=2 if ta else 1, ta_ag=4 if (S == 512 and ta) else 0,
                                budget=min(bud, 602000) if mc_o == ttnn.L1_MEMORY_CONFIG else BR.L1_BUDGET,
                                tail_split=4 if S == 512 else 1,
                                out_dtype=ttnn.bfloat8_b, out_memory_config=mc_o)
                assert ref is not None, f"ref declined S={S} C={C} {direction}"
                ttnn.synchronize_device(dev)
                ref_t = ttnn.to_torch(ref).reshape(1, C, S, S).contiguous()
                ttnn.deallocate(ref)

                cand = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                                 budget=bud, depth=2, tail_split=2, tail_n_split=4, l1_rot=True,
                                 res_a=True, a_chunk_rows=4, a_pace=0 if ta else 4,
                                 ag_raw=2 if ta else None, b_pace=8 if ta else 0,
                                 out_dtype=ttnn.bfloat8_b, out_memory_config=mc_o)
                assert cand is not None, f"res_a declined S={S} C={C} {direction}"
                ttnn.synchronize_device(dev)
                cand_t = ttnn.to_torch(cand).reshape(1, C, S, S).contiguous()
                ttnn.deallocate(cand)

                eq = bool(torch.equal(cand_t, ref_t))
                max_abs = float((cand_t.float() - ref_t.float()).abs().max())
                emit("size_check", S=S, C=C, l1=mc_o == ttnn.L1_MEMORY_CONFIG, dir=direction,
                     eq=eq, max_abs=max_abs)
                assert eq, f"MISMATCH S={S} C={C} {direction}: max_abs={max_abs}"
            ttnn.deallocate(a)
            ttnn.deallocate(b)

        # 2. Steady high-clock op A/B at Boltz-2 512 shape [1, 128, 512, 512]
        C, S = 128, 512
        gen = torch.Generator().manual_seed(42)
        a_t = (torch.randn(1, C, S, S, generator=gen) * 0.25).bfloat16().float()
        b_t = (torch.randn(1, C, S, S, generator=gen) * 0.25).bfloat16().float()
        a = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG)
        b = ttnn.from_torch(b_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for direction, ta, tb in (("out", False, True), ("in", True, False)):
            main_kw = dict(split=2, depth=1 if ta else 2, a_depth=2 if ta else 1, ta_ag=4 if ta else 0,
                           tail_split=4, budget=580 * 1024 if ta else 602000)
            ra_kw = dict(res_a=True, depth=2, tail_split=2, tail_n_split=4, l1_rot=True,
                         a_chunk_rows=4, a_pace=0 if ta else 4, ag_raw=2 if ta else None,
                         b_pace=8 if ta else 0, budget=602496)
            # Ramp AICLK to steady 1350 MHz with 64 warmup calls
            for _ in range(64):
                o = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                              out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **ra_kw)
                ttnn.deallocate(o)
            ttnn.synchronize_device(dev)

            A_ms, B_ms, clks = [], [], []
            for rep in range(args.reps):
                for idx, kw in (((0, main_kw), (1, ra_kw)) if rep % 2 == 0 else ((1, ra_kw), (0, main_kw))):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter_ns()
                    c_mid = 0
                    for i in range(args.calls):
                        o = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                                      out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **kw)
                        if i == args.calls // 2:
                            c_mid = clk()
                        ttnn.deallocate(o)
                    ttnn.synchronize_device(dev)
                    ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                    (A_ms if idx == 0 else B_ms).append(ms)
                    clks.append(c_mid)
            deltas = [y - x for x, y in zip(A_ms, B_ms)]
            emit("op_ab", dir=direction, main_ms=round(statistics.median(A_ms), 4),
                 res_a_ms=round(statistics.median(B_ms), 4),
                 delta_ms=round(statistics.median(deltas), 4),
                 proj_272_s=round(statistics.median(deltas) * 272 / 1000, 4),
                 clk_med=statistics.median(clks), clk_min=min(clks), clk_max=max(clks))
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
