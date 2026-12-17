#!/usr/bin/env python3
"""Round 2 parallel 4-chip traced probe for bzg-kl-diff3:
  --mode ew      (chip 14): dit_ew_f32 GRAN=1,2,3,4 on n2 & n1
  --mode linears (chip 15): 1D mcast for a2t_lin & atom linears + qkv L1->L1 kb sweep
  --mode atom    (chip 22): atom_trans pre-sigmoid + addcmul fusion vs stock multiply+add
  --mode sdpa    (chip 23): Token DiT SDPA (qc=64/128/256 x kc=256/512 x mask_preload x pv_l1acc) + Atom SDPA
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

import torch
import ttnn
from clocksample import during
import tt_bio.tenstorrent as T
from tt_bio import dit_ew_f32
from tt_bio import sdpa_generic as SG


def time_traced(dev, fn, n_ops=10, reps=9):
    out = fn()
    if isinstance(out, ttnn.Tensor):
        ttnn.deallocate(out)
    ttnn.synchronize_device(dev)

    def _body():
        last = None
        for _ in range(n_ops):
            if last is not None and isinstance(last, ttnn.Tensor):
                ttnn.deallocate(last)
            last = fn()
        return last

    tid, out_tr = T.capture_trace(dev, _body)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) * 1000.0 / n_ops)
    ttnn.release_trace(dev, tid)
    if isinstance(out_tr, ttnn.Tensor):
        ttnn.deallocate(out_tr)
    return round(statistics.median(ts), 4), round(min(ts), 4)


def run_ew(dev):
    torch.manual_seed(0)
    a15 = ttnn.from_torch(torch.randn(8, 512, 1536, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    b15 = ttnn.from_torch(torch.randn(8, 512, 1536, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    g15 = ttnn.from_torch(torch.randn(8, 512, 1536, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    a10 = ttnn.from_torch(torch.randn(8, 512, 1024, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    g10 = ttnn.from_torch(torch.randn(8, 512, 1024, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    aa = ttnn.from_torch(torch.randn(8, 140, 32, 256, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    ga = ttnn.from_torch(torch.randn(8, 140, 32, 256, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    aa1 = ttnn.from_torch(torch.randn(8, 140, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    ga1 = ttnn.from_torch(torch.randn(8, 140, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    ms = {}
    with during(period=0.5) as clk:
        for gran in (1, 2, 4):
            for nw in (2, 1):
                tag = f"g{gran}_n{nw}"
                ms[f"sig_1536_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.sigmoid_inplace(a15, gran=g, newton=n) and None)
                ms[f"sw3_1536_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.swiglu3_inplace(a15, b15, g15, gran=g, newton=n) and None)
                ms[f"msig_1024_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.mul_sigmoid_inplace(a10, g10, gran=g, newton=n) and None)
                ms[f"msilu_atom_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.mul_silu_inplace(aa, ga, gran=g, newton=n) and None)
                ms[f"msig_atom_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.mul_sigmoid_inplace(aa1, ga1, gran=g, newton=n) and None)
    for t in (a15, b15, g15, a10, g10, aa, ga, aa1, ga1):
        ttnn.deallocate(t)
    print("R2_EW", json.dumps({"ms": ms, "clock": clk.summary()}, indent=1), flush=True)


def run_linears(dev):
    torch.manual_seed(0)
    ckc = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    res = {}

    def probe_1d_and_2d(label, x_shape, N, in_mc, out_mc, pcs, act=None, flat=False, bias=False):
        x_pt = torch.randn(*x_shape, dtype=torch.bfloat16) * 0.5
        K = x_shape[-1]
        w_pt = torch.randn(K, N, dtype=torch.bfloat16) * 0.04
        b_pt = torch.randn(N, dtype=torch.bfloat16) * 0.02 if bias else None
        x = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=in_mc)
        w = ttnn.from_torch(w_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        b = ttnn.from_torch(b_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev) if bias else None

        def _stock():
            return ttnn.linear(x, w, bias=b, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN,
                               memory_config=out_mc, **({"activation": act} if act else {}))
        o0 = _stock(); ref = ttnn.to_torch(o0); ttnn.deallocate(o0)
        stock_ms = time_traced(dev, _stock)
        rows = [{"name": "stock", "med": stock_ms[0], "min": stock_ms[1], "exact": True, "max_diff": 0.0}]

        x_use = ttnn.reshape(x, (1, -1, K)) if flat else x
        for nm, pc in pcs:
            try:
                def _run(pc=pc):
                    return ttnn.linear(x_use, w, bias=b, compute_kernel_config=ckc, program_config=pc, memory_config=out_mc)
                o = _run(); pt = ttnn.to_torch(o).reshape(ref.shape); ttnn.deallocate(o)
                ms = time_traced(dev, _run)
                rows.append({
                    "name": nm, "med": ms[0], "min": ms[1],
                    "exact": bool(torch.equal(pt, ref)),
                    "max_diff": round(float((pt.float() - ref.float()).abs().max()), 6),
                })
            except Exception as e:
                rows.append({"name": nm, "err": str(e)[:140]})
        for t in (x, w, b):
            if t is not None: ttnn.deallocate(t)
        res[label] = rows

    relu = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
    with during(period=0.5) as clk:
        # 1. a2t_lin [8, 4480, 128] -> 768 relu (M_t=1120, K_t=4, N_t=24)
        probe_1d_and_2d("a2t_lin", (8, 4480, 128), 768, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, [
            ("1D_m10_n24_kb4_1x4", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=1, out_subblock_w=4,
                per_core_M=10, per_core_N=24, fuse_batch=True, fused_activation=relu, mcast_in0=False)),
            ("1D_m10_n24_kb4_2x2", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=2, out_subblock_w=2,
                per_core_M=10, per_core_N=24, fuse_batch=True, fused_activation=relu, mcast_in0=False)),
            ("2D_bh16_bn2_kb4", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=2, out_subblock_w=2,
                out_block_h=16, out_block_w=2,
                per_core_M=112, per_core_N=2, transpose_mcast=False, fused_activation=relu)),
            ("2D_bh14_bn2_kb4", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=2, out_subblock_w=2,
                out_block_h=14, out_block_w=2,
                per_core_M=112, per_core_N=2, transpose_mcast=False, fused_activation=relu)),
        ], act="relu", flat=True)

        # 2. qkv L1->L1 [8, 512, 768] -> 3072 + bias (M_t=128, K_t=24, N_t=96)
        probe_1d_and_2d("qkv_L1_L1", (8, 512, 768), 3072, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("12x10_kb2_1x4", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=2, out_subblock_h=1, out_subblock_w=4, per_core_M=13, per_core_N=8, transpose_mcast=False)),
            ("12x10_kb4_1x4", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=1, out_subblock_w=4, per_core_M=13, per_core_N=8, transpose_mcast=False)),
            ("12x10_kb6_1x4", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=6, out_subblock_h=1, out_subblock_w=4, per_core_M=13, per_core_N=8, transpose_mcast=False)),
            ("12x10_kb8_1x4", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=8, out_subblock_h=1, out_subblock_w=4, per_core_M=13, per_core_N=8, transpose_mcast=False)),
        ], bias=True)

        # 3. atom qkv L1->L1 [8, 4608, 128] -> 384 + bias (M_t=1152, K_t=4, N_t=12)
        probe_1d_and_2d("atom_qkv", (8, 4608, 128), 384, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("1D_m10_n12_kb4_1x4", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=1, out_subblock_w=4,
                per_core_M=10, per_core_N=12, fuse_batch=True, fused_activation=None, mcast_in0=False)),
            ("1D_m10_n12_kb4_2x2", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=2, out_subblock_w=2,
                per_core_M=10, per_core_N=12, fuse_batch=True, fused_activation=None, mcast_in0=False)),
        ], flat=True, bias=True)

        # 4. atom tr_lin L1->L1 [8, 140, 32, 128] -> 256 (M_t=1120, K_t=4, N_t=8)
        probe_1d_and_2d("atom_tr", (8, 140, 32, 128), 256, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("1D_m10_n8_kb4_1x4", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=1, out_subblock_w=4,
                per_core_M=10, per_core_N=8, fuse_batch=True, fused_activation=None, mcast_in0=False)),
            ("1D_m10_n8_kb4_2x2", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=2, out_subblock_w=2,
                per_core_M=10, per_core_N=8, fuse_batch=True, fused_activation=None, mcast_in0=False)),
        ], flat=True)

        # 5. atom b2a L1->L1 [8, 140, 32, 256] -> 128 (M_t=1120, K_t=8, N_t=4)
        probe_1d_and_2d("atom_b2a", (8, 140, 32, 256), 128, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("1D_m10_n4_kb8_1x4", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=8, out_subblock_h=1, out_subblock_w=4,
                per_core_M=10, per_core_N=4, fuse_batch=True, fused_activation=None, mcast_in0=False)),
            ("1D_m10_n4_kb4_1x4", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=4, out_subblock_h=1, out_subblock_w=4,
                per_core_M=10, per_core_N=4, fuse_batch=True, fused_activation=None, mcast_in0=False)),
        ], flat=True)
    res["clock"] = clk.summary()
    print("R2_LINEARS", json.dumps(res, indent=1), flush=True)


def run_atom(dev):
    torch.manual_seed(0)
    res = {}
    with during(period=0.5) as clk:
        r = ttnn.from_torch(torch.randn(8, 140, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        b = ttnn.from_torch(torch.randn(8, 140, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        s = ttnn.from_torch(torch.randn(8, 140, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        s_sig = ttnn.sigmoid(s, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def _stock():
            a = ttnn.multiply(s, b, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
            out = ttnn.add(r, a)
            ttnn.deallocate(a)
            return out

        def _fused():
            return ttnn.addcmul(r, s_sig, b, value=1.0)

        res["atom_trans_gres_stock_ms"] = time_traced(dev, _stock)
        res["atom_trans_gres_addcmul_ms"] = time_traced(dev, _fused)
        for t in (r, b, s, s_sig):
            ttnn.deallocate(t)
    res["clock"] = clk.summary()
    print("R2_ATOM", json.dumps(res, indent=1), flush=True)


def run_sdpa(dev):
    torch.manual_seed(0)
    B, H, S, DH = 8, 16, 512, 64
    qkv = ttnn.from_torch(torch.randn(B, 1, S, 3 * H * DH, dtype=torch.bfloat16) * 0.2,
                          layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    mask = ttnn.from_torch(torch.randn(B, H, S, S, dtype=torch.bfloat16) * 0.1,
                           layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, S, H * DH]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    grid = (int(g.x), int(g.y))
    cores = grid[0] * grid[1]
    scale = DH ** -0.5

    rows = []
    ref_pt = None
    with during(period=0.5) as clk:
        for nm, qc, kc, pv, mp, kvr, use_box in [
            ("cur_256_256_pv0_box",    256, 256, False, False, False, True),
            ("128_256_pv0_box",        128, 256, False, False, False, True),
            ("64_256_pv0_box",          64, 256, False, False, False, True),
            ("256_512_pv0_box",        256, 512, False, False, False, True),
            ("128_512_pv0_box",        128, 512, False, False, False, True),
            ("64_512_pv0_box",          64, 512, False, False, False, True),
            ("128_256_pv0_mp1_box",    128, 256, False, True,  False, True),
            ("64_256_pv0_mp1_box",      64, 256, False, True,  False, True),
            ("128_512_pv0_mp1_box",    128, 512, False, True,  False, True),
            ("64_512_pv0_mp1_box",      64, 512, False, True,  False, True),
            ("128_256_pv1_box",        128, 256, True,  False, False, True),
            ("64_256_pv1_box",          64, 256, True,  False, False, True),
            ("64_128_pv0_box",          64, 128, False, False, False, True),
            ("64_512_pv0_nobox_kvr",    64, 512, False, False, True,  False),
            ("128_512_pv0_nobox_kvr",  128, 512, False, False, True,  False),
        ]:
            try:
                bx = None
                if use_box:
                    bs = SG.box_split(B, H, S // qc, cores)
                    bx = bs[1] if bs else None
                def _run(qc=qc, kc=kc, pv=pv, mp=mp, kvr=kvr, bx=bx):
                    SG.sdpa(dev, qkv, qkv, qkv, mask, out, qc, kc, grid, T._SDPA32_CKC, scale,
                            qkv_fused=H, boxes=bx, pv_l1acc=pv, mask_preload=mp, kv_resident=kvr)
                _run(); ttnn.synchronize_device(dev)
                pt = ttnn.to_torch(out)
                if ref_pt is None:
                    ref_pt = pt
                ms = time_traced(dev, _run)
                rows.append({
                    "name": nm, "med": ms[0], "min": ms[1],
                    "exact": bool(torch.equal(pt, ref_pt)),
                    "max_diff": round(float((pt.float() - ref_pt.float()).abs().max()), 6),
                })
            except Exception as e:
                rows.append({"name": nm, "err": str(e)[:120]})
        for t in (qkv, mask, out):
            ttnn.deallocate(t)
    print("R2_SDPA", json.dumps({"token_sdpa": rows, "clock": clk.summary()}, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ew", "linears", "atom", "sdpa"])
    args = ap.parse_args()
    dev = T.get_device(trace="diffusion")
    {"ew": run_ew, "linears": run_linears, "atom": run_atom, "sdpa": run_sdpa}[args.mode](dev)


if __name__ == "__main__":
    main()
