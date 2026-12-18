#!/usr/bin/env python3
"""Screen B1 (L1 residency), B2 (qkv+g -> qkvg), B4a (mm_gres B=1 blocks), and ln_split G=6 vs G=8.
Traced replay (64 calls per trace, interleaved, AICLK sampled) + exact torch.equal checks."""
from __future__ import annotations
import json, os, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch
import ttnn
import clocksample
from tt_bio import ln_split, mm_gres, tenstorrent as T

torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench_trace(dev, fn, n_ops=32, rounds=10):
    # warm once
    out = fn()
    ttnn.synchronize_device(dev)
    if isinstance(out, (list, tuple)):
        for x in out: ttnn.deallocate(x)
    else:
        ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    outs = []
    for _ in range(n_ops):
        o = fn()
        if isinstance(o, (list, tuple)):
            for x in o: ttnn.deallocate(x)
        else:
            ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    # warm replay
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        times.append((time.perf_counter() - t0) * 1e6 / n_ops)
    ttnn.release_trace(dev, tid)
    return st.median(times), min(times)

def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    try:
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        grid = (int(dev.compute_with_storage_grid_size().x), int(dev.compute_with_storage_grid_size().y))
        core_grid = ttnn.CoreGrid(y=grid[1], x=grid[0])
        print(f"Device grid: {grid}", flush=True)

        # ---- B2: qkv + g vs qkvg ----
        x_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
        wq_t = torch.randn(768, 3072, dtype=torch.bfloat16) * 0.04
        bq_t = torch.randn(1, 3072, dtype=torch.bfloat16) * 0.04
        wg_t = torch.randn(768, 1024, dtype=torch.bfloat16) * 0.04
        wqg_t = torch.cat([wq_t, wg_t], dim=-1).contiguous()
        bqg_t = torch.cat([bq_t, torch.zeros(1, 1024, dtype=torch.bfloat16)], dim=-1).contiguous()

        x_dram = to_tt(x_t, dev, ttnn.DRAM_MEMORY_CONFIG)
        x_l1 = to_tt(x_t, dev, ttnn.L1_MEMORY_CONFIG)
        wq = to_tt(wq_t, dev); bq = to_tt(bq_t, dev); wg = to_tt(wg_t, dev)
        wqg = to_tt(wqg_t, dev); bqg = to_tt(bqg_t, dev)

        ref_qkv = ttnn.to_torch(ttnn.linear(x_dram, wq, bias=bq, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
        ref_g = ttnn.to_torch(ttnn.linear(x_dram, wg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
        got_qkv_l1 = ttnn.to_torch(ttnn.linear(x_l1, wq, bias=bq, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
        got_qkvg = ttnn.to_torch(ttnn.linear(x_dram, wqg, bias=bqg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
        got_qkvg_l1 = ttnn.to_torch(ttnn.linear(x_l1, wqg, bias=bqg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))

        print("B2 parity:", {
            "qkv_l1_eq": bool(torch.equal(ref_qkv, got_qkv_l1)),
            "qkvg_qkv_eq": bool(torch.equal(ref_qkv, got_qkvg[..., :3072])),
            "qkvg_qkv_max": float((ref_qkv - got_qkvg[..., :3072]).abs().max()),
            "qkvg_g_eq": bool(torch.equal(ref_g, got_qkvg[..., 3072:])),
            "qkvg_g_max": float((ref_g - got_qkvg[..., 3072:]).abs().max()),
            "qkvg_l1_eq": bool(torch.equal(got_qkvg, got_qkvg_l1)),
        }, flush=True)

        # ---- B4a: mm_gres blocks at Mt=16, Nt=24 ----
        o_t = torch.randn(1, 512, 1024, dtype=torch.bfloat16) * 0.5
        wo_t = torch.randn(1024, 768, dtype=torch.bfloat16) * 0.04
        h_t = torch.randn(1, 512, 1536, dtype=torch.bfloat16) * 0.5
        wh_t = torch.randn(1536, 768, dtype=torch.bfloat16) * 0.04
        res_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
        so_t = torch.sigmoid(torch.randn(1, 512, 36864, dtype=torch.bfloat16))

        o_l1 = to_tt(o_t, dev, ttnn.L1_MEMORY_CONFIG)
        wo = to_tt(wo_t, dev)
        h_dram = to_tt(h_t, dev)
        # block-sharded hidden like fc12g (8x8 grid, pm=2, pn=6)
        c88 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
        mc_bs = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                                  ttnn.ShardSpec(c88, [64, 192], ttnn.ShardOrientation.ROW_MAJOR))
        h_bs = ttnn.to_memory_config(h_dram, mc_bs)
        wh = to_tt(wh_t, dev)
        res_dram = to_tt(res_t, dev, ttnn.DRAM_MEMORY_CONFIG)
        res_l1 = to_tt(res_t, dev, ttnn.L1_MEMORY_CONFIG)
        so = to_tt(so_t, dev)
        win = (so, 0, 768, None)

        ref_o = ttnn.to_torch(mm_gres.matmul_gate_add(o_l1, wo, None, win, res_dram, (4, 4, 3, 1, 3), grid, ckc, transpose=True))
        ref_b = ttnn.to_torch(mm_gres.matmul_gate_add(h_bs, wh, None, win, res_dram, (4, 4, 3, 1, 3), grid, ckc, transpose=True))

        gres_cfgs = [
            ("shipped_443_11x10_dram", (4, 4, 3, 1, 3), grid, True, res_dram, ttnn.DRAM_MEMORY_CONFIG),
            ("shipped_443_11x10_l1",   (4, 4, 3, 1, 3), grid, True, res_l1,   ttnn.L1_MEMORY_CONFIG),
            ("m2_243_11x10_dram",      (2, 4, 3, 1, 3), grid, True, res_dram, ttnn.DRAM_MEMORY_CONFIG),
            ("m2_243_8x8_dram",        (2, 4, 3, 1, 3), (8, 8), True, res_dram, ttnn.DRAM_MEMORY_CONFIG),
            ("m2_243_8x8_l1",          (2, 4, 3, 1, 3), (8, 8), True, res_l1,   ttnn.L1_MEMORY_CONFIG),
            ("m2_244_8x6_dram",        (2, 4, 4, 1, 4), (8, 6), True, res_dram, ttnn.DRAM_MEMORY_CONFIG),
            ("m2_244_8x6_l1",          (2, 4, 4, 1, 4), (8, 6), True, res_l1,   ttnn.L1_MEMORY_CONFIG),
            ("m2_242_8x10_T_l1",       (2, 4, 2, 1, 2), (8, 10), True, res_l1,  ttnn.L1_MEMORY_CONFIG),
            ("m2_242_10x8_F_l1",       (2, 4, 2, 1, 2), (10, 8), False, res_l1, ttnn.L1_MEMORY_CONFIG),
            ("m2_243_8x8_F_l1",        (2, 4, 3, 1, 3), (8, 8), False, res_l1,  ttnn.L1_MEMORY_CONFIG),
        ]

        res = {}
        with clocksample.during(period=0.2) as clk:
            # B2 timings
            res["b2_qkv_dram"] = bench_trace(dev, lambda: ttnn.linear(x_dram, wq, bias=bq, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
            res["b2_g_dram"]   = bench_trace(dev, lambda: ttnn.linear(x_dram, wg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
            res["b2_qkv_l1"]   = bench_trace(dev, lambda: ttnn.linear(x_l1, wq, bias=bq, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
            res["b2_g_l1"]     = bench_trace(dev, lambda: ttnn.linear(x_l1, wg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
            res["b2_qkvg_dram"]= bench_trace(dev, lambda: ttnn.linear(x_dram, wqg, bias=bqg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
            res["b2_qkvg_l1"]  = bench_trace(dev, lambda: ttnn.linear(x_l1, wqg, bias=bqg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG))
            # Also try 128 N-tiles minimal_matmul for qkvg? Wait first check plain ttnn.linear
            res["b2_pair_dram"] = bench_trace(dev, lambda: (
                ttnn.linear(x_dram, wq, bias=bq, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG),
                ttnn.linear(x_dram, wg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG),
            ))
            res["b2_pair_l1"] = bench_trace(dev, lambda: (
                ttnn.linear(x_l1, wq, bias=bq, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG),
                ttnn.linear(x_l1, wg, compute_kernel_config=ckc, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG),
            ))

            # B4a timings
            for name, blk, gr, tr, r_in, out_mc in gres_cfgs:
                got_o = ttnn.to_torch(mm_gres.matmul_gate_add(o_l1, wo, None, win, r_in, blk, gr, ckc, memory_config=out_mc, transpose=tr))
                got_b = ttnn.to_torch(mm_gres.matmul_gate_add(h_bs, wh, None, win, r_in, blk, gr, ckc, memory_config=out_mc, transpose=tr))
                eq_o = bool(torch.equal(ref_o, got_o))
                eq_b = bool(torch.equal(ref_b, got_b))
                max_o = float((ref_o - got_o).abs().max())
                max_b = float((ref_b - got_b).abs().max())
                to_med, _ = bench_trace(dev, lambda blk=blk, gr=gr, tr=tr, r_in=r_in, out_mc=out_mc:
                    mm_gres.matmul_gate_add(o_l1, wo, None, win, r_in, blk, gr, ckc, memory_config=out_mc, transpose=tr))
                tb_med, _ = bench_trace(dev, lambda blk=blk, gr=gr, tr=tr, r_in=r_in, out_mc=out_mc:
                    mm_gres.matmul_gate_add(h_bs, wh, None, win, r_in, blk, gr, ckc, memory_config=out_mc, transpose=tr))
                res[f"gres_{name}"] = {"o_us": round(to_med, 2), "b_us": round(tb_med, 2),
                                       "eq_o": eq_o, "eq_b": eq_b, "max_o": max_o, "max_b": max_b}

            # ln_split.adaln baseline timing
            sc_t = torch.randn(1, 512, 36864, dtype=torch.bfloat16) * 0.5
            sh_t = torch.randn(1, 512, 36864, dtype=torch.bfloat16) * 0.5
            sc = to_tt(sc_t, dev); sh = to_tt(sh_t, dev)
            w_sc = (sc, 0, 768, None); w_sh = (sh, 0, 768, None)
            res["ln_split_dram"] = bench_trace(dev, lambda: ln_split.adaln(res_dram, w_sc, w_sh, sig_w=True))

        print("\n=== AICLK ===", clk.summary())
        print("\n=== B2 (qkv + g vs qkvg) ===")
        for k in ["b2_qkv_dram", "b2_g_dram", "b2_pair_dram", "b2_qkvg_dram", "b2_qkv_l1", "b2_g_l1", "b2_pair_l1", "b2_qkvg_l1"]:
            print(f"  {k:16s}: med={res[k][0]:6.2f} us  min={res[k][1]:6.2f} us")
        print("\n=== B4a (mm_gres B=1 configs) ===")
        for name, *_ in gres_cfgs:
            r = res[f"gres_{name}"]
            print(f"  {name:24s}: o={r["o_us"]:6.2f} us (eq={r["eq_o"]} max={r["max_o"]:.4g})  b={r["b_us"]:6.2f} us (eq={r["eq_b"]} max={r["max_b"]:.4g})")
        print(f"\n=== ln_split.adaln (DRAM->DRAM) === med={res["ln_split_dram"][0]:.2f} us  min={res["ln_split_dram"][1]:.2f} us")
        Path("perf/bzx_ditfuse/out/probe_boundaries.json").write_text(json.dumps({"aiclk": clk.summary(), "res": res}, indent=1))
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    main()
