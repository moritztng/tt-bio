#!/usr/bin/env python3
"""Parallel 4-chip traced probe for bzg-kl-diff3:
  --mode ew2     (chip 14): dit_ew_f32 v2 (GRAN=4/8/12, NEWTON=1/2, zero-reinit swiglu3) accuracy + traced timing
  --mode linears (chip 15): ProgramConfig sweep for tr_lin L1->L1, gate_proj L1->L1, a2t_lin, atom DiT linears + bit-exactness
  --mode sbmm    (chip 22): sparse_bmm for a2t and t2a: exactness + traced timing vs stock permute+matmul+permute
  --mode sdpa    (chip 23): Token DiT SDPA + Atom DiT SDPA traced config sweep
"""
from __future__ import annotations

import argparse
import json
import os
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
from tt_bio import dit_ew_f32, sparse_bmm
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


def run_ew2(dev):
    torch.manual_seed(0)
    res = {}
    with during(period=0.5) as clk:
        # 1. Accuracy vs fp64-RNE-bf16 for NEWTON=1 and NEWTON=2
        for newton in (2, 1):
            a_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16)
            b_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16)
            g_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16)
            ref_sig = torch.sigmoid(a_pt.double()).float().bfloat16()
            ref_sw3 = (a_pt.double() * b_pt.double() * g_pt.double() * torch.sigmoid(g_pt.double())).float().bfloat16()

            t_a = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            dit_ew_f32.sigmoid_inplace(t_a, gran=8, newton=newton)
            o_sig = ttnn.to_torch(t_a); ttnn.deallocate(t_a)

            t_a = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            t_b = ttnn.from_torch(b_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            t_g = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            dit_ew_f32.swiglu3_inplace(t_a, t_b, t_g, gran=8, newton=newton)
            o_sw3 = ttnn.to_torch(t_a)
            for t in (t_a, t_b, t_g): ttnn.deallocate(t)

            res[f"acc_newton{newton}"] = {
                "sig_pct_eq": round(100.0 * float((o_sig == ref_sig).float().mean()), 4),
                "sig_bias": round(float((o_sig.double() - torch.sigmoid(a_pt.double())).mean()), 8),
                "sw3_pct_eq": round(100.0 * float((o_sw3 == ref_sw3).float().mean()), 4),
                "sw3_bias": round(float((o_sw3.double() - (a_pt.double() * b_pt.double() * g_pt.double() * torch.sigmoid(g_pt.double()))).mean()), 8),
            }

        # 2. Traced timing sweep across GRAN=4/8/12 and NEWTON=2/1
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
        ms["sig_1536_stock"] = time_traced(dev, lambda: ttnn.sigmoid(a15, memory_config=ttnn.L1_MEMORY_CONFIG))
        ms["sw3_1536_stock"] = time_traced(dev, lambda: (ttnn.multiply_(g15, a15, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]), ttnn.multiply_(g15, b15)) and None)
        ms["msig_1024_stock"] = time_traced(dev, lambda: ttnn.multiply_(a10, g10, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]) and None)
        ms["msilu_atom_stock"] = time_traced(dev, lambda: ttnn.multiply_(ga, aa, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]) and None)
        ms["msig_atom_stock"] = time_traced(dev, lambda: ttnn.multiply_(aa1, ga1, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]) and None)

        for gran in (4, 8, 12):
            for nw in (2, 1):
                tag = f"g{gran}_n{nw}"
                ms[f"sig_1536_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.sigmoid_inplace(a15, gran=g, newton=n) and None)
                ms[f"sw3_1536_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.swiglu3_inplace(a15, b15, g15, gran=g, newton=n) and None)
                ms[f"msig_1024_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.mul_sigmoid_inplace(a10, g10, gran=g, newton=n) and None)
                ms[f"msilu_atom_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.mul_silu_inplace(aa, ga, gran=g, newton=n) and None)
                ms[f"msig_atom_{tag}"] = time_traced(dev, lambda g=gran, n=nw: dit_ew_f32.mul_sigmoid_inplace(aa1, ga1, gran=g, newton=n) and None)

        for t in (a15, b15, g15, a10, g10, aa, ga, aa1, ga1):
            ttnn.deallocate(t)
        res["ms"] = ms
    res["clock"] = clk.summary()
    print("PROBE_EW2", json.dumps(res, indent=1), flush=True)


def run_linears(dev):
    torch.manual_seed(0)
    ckc = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    res = {}

    def probe_lin(label, x_shape, N, in_mc, out_mc, cfgs, act=None, flat=False, bias=False):
        x_pt = torch.randn(*x_shape, dtype=torch.bfloat16) * 0.5
        K = x_shape[-1]
        w_pt = torch.randn(K, N, dtype=torch.bfloat16) * 0.04
        b_pt = torch.randn(N, dtype=torch.bfloat16) * 0.02 if bias else None
        x = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=in_mc)
        w = ttnn.from_torch(w_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        b = ttnn.from_torch(b_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev) if bias else None

        # Stock reference
        def _stock():
            return ttnn.linear(x, w, bias=b, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN,
                               memory_config=out_mc, **({"activation": act} if act else {}))
        o0 = _stock()
        ref = ttnn.to_torch(o0); ttnn.deallocate(o0)
        stock_ms = time_traced(dev, _stock)
        rows = [{"name": "stock", "med": stock_ms[0], "min": stock_ms[1], "exact": True, "max_diff": 0.0}]

        x_use = ttnn.reshape(x, (1, -1, K)) if flat else x
        for nm, gx, gy, pm, pn, kb, sh, sw, tr in cfgs:
            try:
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                    in0_block_w=kb, out_subblock_h=sh, out_subblock_w=sw,
                    per_core_M=pm, per_core_N=pn, transpose_mcast=tr,
                    **({"fused_activation": ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)} if act == "relu" else {}),
                )
                def _run(pc=pc):
                    return ttnn.linear(x_use, w, bias=b, compute_kernel_config=ckc, program_config=pc, memory_config=out_mc)
                o = _run()
                pt = ttnn.to_torch(o).reshape(ref.shape); ttnn.deallocate(o)
                ms = time_traced(dev, _run)
                rows.append({
                    "name": nm, "med": ms[0], "min": ms[1],
                    "exact": bool(torch.equal(pt, ref)),
                    "max_diff": round(float((pt.float() - ref.float()).abs().max()), 6),
                })
            except Exception as e:
                rows.append({"name": nm, "err": str(e)[:120]})

        for t in (x, w, b):
            if t is not None: ttnn.deallocate(t)
        res[label] = rows

    with during(period=0.5) as clk:
        # 1. tr_lin L1->L1 [8, 512, 768] -> 1536 (72x/step)
        probe_lin("tr_lin_768_1536_L1", (8, 512, 768), 1536, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("12x10_kb2_1x4", 12, 10, 13, 4, 2, 1, 4, False),
            ("12x10_kb4_1x4", 12, 10, 13, 4, 4, 1, 4, False),
            ("12x10_kb6_1x4", 12, 10, 13, 4, 6, 1, 4, False),
            ("12x10_kb8_1x4", 12, 10, 13, 4, 8, 1, 4, False),
            ("12x10_kb12_1x4", 12, 10, 13, 4, 12, 1, 4, False),
        ])
        # 2. gate_proj L1->L1 [8, 512, 768] -> 1024 (24x/step)
        probe_lin("gate_proj_768_1024_L1", (8, 512, 768), 1024, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("11x10_kb2_1x3", 11, 10, 13, 3, 2, 1, 3, False),
            ("11x10_kb6_1x3", 11, 10, 13, 3, 6, 1, 3, False),
            ("11x10_kb8_1x3", 11, 10, 13, 3, 8, 1, 3, False),
            ("8x10_kb8_1x4",   8, 10, 13, 4, 8, 1, 4, False),
            ("12x10_kb8_1x3", 12, 10, 13, 3, 8, 1, 3, False),
        ])
        # 3. a2t linear DRAM->DRAM [8, 4480, 128] -> 768 relu (1x/step, 0.495ms today!)
        probe_lin("a2t_lin_128_768_relu", (8, 4480, 128), 768, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, [
            ("12x10_kb4_2x2", 12, 10, 112, 2, 4, 2, 2, False),
            ("12x10_kb4_1x2", 12, 10, 112, 2, 4, 1, 2, False),
            ("12x10_kb2_2x2", 12, 10, 112, 2, 2, 2, 2, False),
            ("8x10_kb4_1x3",   8, 10, 112, 3, 4, 1, 3, False),
            ("12x10_kb4_2x2_tr", 12, 10, 94, 3, 4, 1, 3, True),
        ], act="relu", flat=True)
        # 4. atom qkv L1->L1 [8, 4608, 128] -> 384 + bias (6x/step)
        probe_lin("atom_qkv_128_384_L1", (8, 4608, 128), 384, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("12x10_kb4_4x1", 12, 10, 116, 1, 4, 4, 1, False),
            ("12x10_kb4_2x1", 12, 10, 116, 1, 4, 2, 1, False),
            ("6x10_kb4_2x2",   6, 10, 116, 2, 4, 2, 2, False),
            ("12x10_kb4_tr",  12, 10, 96,  2, 4, 2, 2, True),
        ], flat=True, bias=True)
        # 5. atom tr_lin L1->L1 [8, 140, 32, 128] -> 256 (12x/step)
        probe_lin("atom_tr_128_256_L1", (8, 140, 32, 128), 256, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("8x10_kb4_4x1",   8, 10, 112, 1, 4, 4, 1, False),
            ("8x10_kb4_2x1",   8, 10, 112, 1, 4, 2, 1, False),
            ("4x10_kb4_2x2",   4, 10, 112, 2, 4, 2, 2, False),
            ("12x10_kb4_tr",  12, 10, 94,  1, 4, 2, 1, True),
        ], flat=True)
        # 6. atom b2a L1->L1 [8, 140, 32, 256] -> 128 (6x/step)
        probe_lin("atom_b2a_256_128_L1", (8, 140, 32, 256), 128, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, [
            ("4x10_kb8_4x1",   4, 10, 112, 1, 8, 4, 1, False),
            ("4x10_kb4_4x1",   4, 10, 112, 1, 4, 4, 1, False),
            ("12x10_kb8_tr",  12, 10, 94,  1, 8, 2, 1, True),
        ], flat=True)
    res["clock"] = clk.summary()
    print("PROBE_LINEARS", json.dumps(res, indent=1), flush=True)


def run_sbmm(dev):
    torch.manual_seed(0)
    ckc = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    B, N_real, N_pad, S = 8, 4128, 4480, 512
    # Realistic 1-hot atom_to_token: ~8 atoms/token, padded atoms 4128..4479 all zero
    a2t_pt = torch.zeros(B, N_pad, S, dtype=torch.bfloat16)
    for b in range(B):
        # Slightly varied atom counts per token (6..11) across batch elements
        pos = 0
        for t in range(S):
            cnt = 6 + ((t + b * 3) % 6)
            if pos + cnt > N_real:
                cnt = max(0, N_real - pos)
            if cnt > 0:
                a2t_pt[b, pos:pos + cnt, t] = 1.0
                pos += cnt
    a2t_norm_pt = (a2t_pt.float() / (a2t_pt.float().sum(dim=1, keepdim=True) + 1e-6)).bfloat16()
    a2t_norm_t_pt = a2t_norm_pt.transpose(1, 2).contiguous()  # [B, 512, 4480]

    a_pt = torch.randn(B, N_pad, 768, dtype=torch.bfloat16)
    aq_pt = torch.randn(B, S, 128, dtype=torch.bfloat16)

    res = {}
    with during(period=0.5) as clk:
        # --- a2t ---
        a_tt = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        wn_tt = ttnn.from_torch(a2t_norm_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        wnt_tt = ttnn.from_torch(a2t_norm_t_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        st_a2t, ks_a2t = sparse_bmm.build_window_meta(a2t_norm_t_pt, dev)

        def _a2t_stock():
            x = ttnn.matmul(a_tt, wn_tt, transpose_a=True, compute_kernel_config=ckc)
            y = ttnn.permute(x, (0, 2, 1))
            ttnn.deallocate(x)
            return y

        def _a2t_ours():
            return sparse_bmm.sparse_bmm(wnt_tt, a_tt, st_a2t, ks_a2t, ckc)

        o_ref = _a2t_stock(); ref_pt = ttnn.to_torch(o_ref); ttnn.deallocate(o_ref)
        o_our = _a2t_ours(); our_pt = ttnn.to_torch(o_our); ttnn.deallocate(o_our)
        ref64 = torch.bmm(a2t_norm_t_pt.double(), a_pt.double())

        res["a2t"] = {
            "k_span": ks_a2t,
            "stock_ms": time_traced(dev, _a2t_stock),
            "ours_ms": time_traced(dev, _a2t_ours),
            "bit_exact_vs_stock": bool(torch.equal(our_pt, ref_pt)),
            "max_vs_stock": round(float((our_pt.float() - ref_pt.float()).abs().max()), 6),
            "our_rel_l2_f64": round(float((our_pt.double() - ref64).norm() / ref64.norm()), 6),
            "stock_rel_l2_f64": round(float((ref_pt.double() - ref64).norm() / ref64.norm()), 6),
        }

        # --- t2a ---
        aq_tt = ttnn.from_torch(aq_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        w_tt = ttnn.from_torch(a2t_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        st_t2a, ks_t2a = sparse_bmm.build_window_meta(a2t_pt, dev)

        def _t2a_stock():
            p1 = ttnn.permute(aq_tt, (0, 2, 1))
            m = ttnn.matmul(p1, w_tt, transpose_b=True, compute_kernel_config=ckc)
            ttnn.deallocate(p1)
            p2 = ttnn.permute(m, (0, 2, 1))
            ttnn.deallocate(m)
            return p2

        def _t2a_ours():
            return sparse_bmm.sparse_bmm(w_tt, aq_tt, st_t2a, ks_t2a, ckc)

        o_ref = _t2a_stock(); ref_pt = ttnn.to_torch(o_ref); ttnn.deallocate(o_ref)
        o_our = _t2a_ours(); our_pt = ttnn.to_torch(o_our); ttnn.deallocate(o_our)
        ref64 = torch.bmm(a2t_pt.double(), aq_pt.double())

        res["t2a"] = {
            "k_span": ks_t2a,
            "stock_ms": time_traced(dev, _t2a_stock),
            "ours_ms": time_traced(dev, _t2a_ours),
            "bit_exact_vs_stock": bool(torch.equal(our_pt, ref_pt)),
            "max_vs_stock": round(float((our_pt.float() - ref_pt.float()).abs().max()), 6),
            "our_rel_l2_f64": round(float((our_pt.double() - ref64).norm() / ref64.norm()), 6),
            "stock_rel_l2_f64": round(float((ref_pt.double() - ref64).norm() / ref64.norm()), 6),
        }

        for t in (a_tt, wn_tt, wnt_tt, st_a2t, aq_tt, w_tt, st_t2a):
            ttnn.deallocate(t)
    res["clock"] = clk.summary()
    print("PROBE_SBMM", json.dumps(res, indent=1), flush=True)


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
    scale = DH ** -0.5

    res = {}
    with during(period=0.5) as clk:
        # Current served config: _sdpa32_chunks with dit_qbox on
        _, _, _, boxes_qbox = T._sdpa32_chunks(dev, B, H, S)
        # Sweep q_chunk, k_chunk, pv_l1acc, kv_resident, boxes
        rows = []
        ref_pt = None
        for nm, qc, kc, pv, mp, kvr, use_box in [
            ("cur_64_128_pv1_box",   64, 128, True,  False, False, True),
            ("64_256_pv1_box",       64, 256, True,  False, False, True),
            ("64_512_pv1_box",       64, 512, True,  False, False, True),
            ("64_128_pv0_mp1_box",   64, 128, False, True,  False, True),
            ("64_256_pv0_mp1_box",   64, 256, False, True,  False, True),
            ("128_128_pv1_box",     128, 128, True,  False, False, True),
            ("128_256_pv1_box",     128, 256, True,  False, False, True),
            ("128_512_pv1_box",     128, 512, True,  False, False, True),
            ("64_256_pv1_nobox_kvr", 64, 256, True,  False, True,  False),
            ("64_128_pv1_nobox_kvr", 64, 128, True,  False, True,  False),
        ]:
            try:
                bx = None
                if use_box:
                    n_q = S // qc
                    bx = SG.boxes(B * H, n_q, grid[0] * grid[1])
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
        res["token_sdpa"] = rows
        for t in (qkv, mask, out):
            ttnn.deallocate(t)
    res["clock"] = clk.summary()
    print("PROBE_SDPA", json.dumps(res, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ew2", "linears", "sbmm", "sdpa"])
    args = ap.parse_args()
    dev = T.get_device(trace="diffusion")
    if args.mode == "ew2":
        run_ew2(dev)
    elif args.mode == "linears":
        run_linears(dev)
    elif args.mode == "sbmm":
        run_sbmm(dev)
    elif args.mode == "sdpa":
        run_sdpa(dev)


if __name__ == "__main__":
    main()
