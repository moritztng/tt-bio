#!/usr/bin/env python3
"""Surgical op probes on Blackhole .33 for bzg-kl-diff3 top-3 gap-to-roof families.

Modes:
  --mode fam1   : dit_cond_l1 fused sigmoid, transition fused silu, gate_proj fused sigmoid, L1 mul timings + fp64 err
  --mode fam2   : mm_gres block sweep at B=8 S=512 (K=1024, 1536 -> N=768) vs ttnn.linear + bit-exactness
  --mode fam3   : token SDPA _sdpa32_fused chunk/option sweep at B=8 S=512 + atom_to_token matmul alternatives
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
from tt_bio import mm_gres, sdpa_generic as SG


def bench(dev, fn, n_warm=5, n_rep=30):
    for _ in range(n_warm):
        out = fn()
        if isinstance(out, ttnn.Tensor):
            ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    ts = []
    out_last = None
    for i in range(n_rep):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(dev)
        ts.append(1e3 * (time.perf_counter() - t0))
        if i == n_rep - 1:
            out_last = out
        elif isinstance(out, ttnn.Tensor):
            ttnn.deallocate(out)
    return round(statistics.median(ts), 4), round(min(ts), 4), out_last


def err_stats(a: torch.Tensor, ref64: torch.Tensor, base: torch.Tensor | None = None):
    af = a.float().double()
    d = (af - ref64).abs()
    res = dict(
        max_abs_f64=round(float(d.max()), 6),
        mean_abs_f64=round(float(d.mean()), 6),
        rel_l2_f64=round(float(d.norm() / (ref64.norm() + 1e-12)), 6),
    )
    if base is not None:
        res["bit_exact"] = bool(torch.equal(a, base))
        res["max_vs_base"] = round(float((a.float() - base.float()).abs().max()), 6)
    return res


def run_fam1(dev):
    torch.manual_seed(0)
    ckc = ttnn.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    ckc_approx = ttnn.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=True,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    x_pt = torch.randn(8, 512, 768, dtype=torch.bfloat16)
    w15_pt = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.04
    b15_pt = torch.randn(1536, dtype=torch.bfloat16) * 0.1
    w10_pt = torch.randn(768, 1024, dtype=torch.bfloat16) * 0.04

    x_d = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x_l = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    w15 = ttnn.from_torch(w15_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    b15 = ttnn.from_torch(b15_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    w10 = ttnn.from_torch(w10_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)

    ref_sig15 = torch.sigmoid(x_pt.double() @ w15_pt.double() + b15_pt.double())
    ref_silu15 = torch.nn.functional.silu(x_pt.double() @ w15_pt.double())
    ref_sig10 = torch.sigmoid(x_pt.double() @ w10_pt.double())

    cfg_base = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=2, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
    )
    cfg_sig = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=2, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID),
    )
    cfg_sig_kb4 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=4, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID),
    )

    with during(period=0.5) as clk:
        # 1) dit_cond_l1: linear + separate ttnn.sigmoid vs fused_activation in program_config
        def cond_sep():
            y = ttnn.linear(x_d, w15, bias=b15, compute_kernel_config=ckc, program_config=cfg_base, memory_config=ttnn.L1_MEMORY_CONFIG)
            s = ttnn.sigmoid(y, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(y)
            return s

        m_sep, mn_sep, o_sep = bench(dev, cond_sep)
        base_sig15 = ttnn.to_torch(o_sep)
        ttnn.deallocate(o_sep)

        def cond_fused():
            return ttnn.linear(x_d, w15, bias=b15, compute_kernel_config=ckc, program_config=cfg_sig, memory_config=ttnn.L1_MEMORY_CONFIG)

        m_fus, mn_fus, o_fus = bench(dev, cond_fused)
        fus_sig15 = ttnn.to_torch(o_fus)
        ttnn.deallocate(o_fus)

        def cond_fused_kb4():
            return ttnn.linear(x_d, w15, bias=b15, compute_kernel_config=ckc, program_config=cfg_sig_kb4, memory_config=ttnn.L1_MEMORY_CONFIG)

        m_f4, mn_f4, o_f4 = bench(dev, cond_fused_kb4)
        f4_sig15 = ttnn.to_torch(o_f4)
        ttnn.deallocate(o_f4)

        def cond_auto_sig():
            return ttnn.linear(x_d, w15, bias=b15, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN,
                               activation="sigmoid", memory_config=ttnn.L1_MEMORY_CONFIG)

        m_as, mn_as, o_as = bench(dev, cond_auto_sig)
        as_sig15 = ttnn.to_torch(o_as)
        ttnn.deallocate(o_as)

        # Also test sh (no bias, no act) DRAM vs L1, kb=2 vs kb=4 vs auto
        def cond_sh_base():
            return ttnn.linear(x_d, w15, compute_kernel_config=ckc, program_config=cfg_base, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m_shb, _, o_shb = bench(dev, cond_sh_base); shb_pt = ttnn.to_torch(o_shb); ttnn.deallocate(o_shb)

        def cond_sh_auto():
            return ttnn.linear(x_d, w15, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m_sha, _, o_sha = bench(dev, cond_sh_auto); sha_pt = ttnn.to_torch(o_sha); ttnn.deallocate(o_sha)

        # 2) Transition gates: linear + multiply_(SILU) vs linear(activation="silu")
        a_sw_l = ttnn.linear(x_l, w15, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
        def tr_sep():
            g = ttnn.linear(x_l, w15, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            # non-inplace so a_sw_l stays valid across reps
            out = ttnn.multiply(g, a_sw_l, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(g)
            return out
        m_trs, _, o_trs = bench(dev, tr_sep); trs_pt = ttnn.to_torch(o_trs); ttnn.deallocate(o_trs)

        def tr_lin_plain():
            return ttnn.linear(x_l, w15, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
        m_trlp, _, o_trlp = bench(dev, tr_lin_plain); ttnn.deallocate(o_trlp)

        def tr_lin_silu():
            return ttnn.linear(x_l, w15, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, activation="silu", memory_config=ttnn.L1_MEMORY_CONFIG)
        m_trls, _, o_trls = bench(dev, tr_lin_silu); trls_pt = ttnn.to_torch(o_trls); ttnn.deallocate(o_trls)

        # Check silu_f32 overlay if available? (Not enabled in this proc unless requested)
        def tr_lin_silu_app():
            return ttnn.linear(x_l, w15, compute_kernel_config=ckc_approx, core_grid=T.CORE_GRID_MAIN, activation="silu", memory_config=ttnn.L1_MEMORY_CONFIG)
        m_trlsa, _, o_trlsa = bench(dev, tr_lin_silu_app); trlsa_pt = ttnn.to_torch(o_trlsa); ttnn.deallocate(o_trlsa)

        def tr_mul_plain():
            return ttnn.multiply(a_sw_l, a_sw_l, memory_config=ttnn.L1_MEMORY_CONFIG)
        m_trmp, _, o_trmp = bench(dev, tr_mul_plain); ttnn.deallocate(o_trmp)
        ttnn.deallocate(a_sw_l)

        # 3) _gate_proj + _gate_out: linear + multiply_(SIGMOID) vs linear(activation="sigmoid")
        o_l1 = ttnn.linear(x_l, w10, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
        def gp_plain():
            return ttnn.linear(x_l, w10, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
        m_gpp, _, o_gpp = bench(dev, gp_plain); ttnn.deallocate(o_gpp)

        def gp_sig():
            return ttnn.linear(x_l, w10, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, activation="sigmoid", memory_config=ttnn.L1_MEMORY_CONFIG)
        m_gps, _, o_gps = bench(dev, gp_sig); gps_pt = ttnn.to_torch(o_gps); ttnn.deallocate(o_gps)

        def gp_sep_sig():
            g = ttnn.linear(x_l, w10, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            s = ttnn.sigmoid(g, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(g)
            return s
        m_gpss, _, o_gpss = bench(dev, gp_sep_sig); gpss_pt = ttnn.to_torch(o_gpss); ttnn.deallocate(o_gpss)

        def go_mul_sig():
            return ttnn.multiply(o_l1, o_l1, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=ttnn.L1_MEMORY_CONFIG)
        m_gms, _, o_gms = bench(dev, go_mul_sig); ttnn.deallocate(o_gms)

        def go_mul_plain():
            return ttnn.multiply(o_l1, o_l1, memory_config=ttnn.L1_MEMORY_CONFIG)
        m_gmp, _, o_gmp = bench(dev, go_mul_plain); ttnn.deallocate(o_gmp)
        ttnn.deallocate(o_l1)

    res = dict(
        clock=clk.line(),
        cond_sep_ms=m_sep,
        cond_fused_kb2_ms=m_fus,
        cond_fused_kb4_ms=m_f4,
        cond_auto_sig_ms=m_as,
        cond_sep_err=err_stats(base_sig15, ref_sig15),
        cond_fused_kb2_err=err_stats(fus_sig15, ref_sig15, base_sig15),
        cond_fused_kb4_err=err_stats(f4_sig15, ref_sig15, base_sig15),
        cond_auto_sig_err=err_stats(as_sig15, ref_sig15, base_sig15),
        cond_sh_base_ms=m_shb,
        cond_sh_auto_ms=m_sha,
        cond_sh_auto_eq=bool(torch.equal(shb_pt, sha_pt)),
        tr_sep_ms=m_trs,
        tr_lin_plain_ms=m_trlp,
        tr_lin_silu_ms=m_trls,
        tr_lin_silu_approx_ms=m_trlsa,
        tr_mul_plain_ms=m_trmp,
        tr_lin_silu_err=err_stats(trls_pt, ref_silu15),
        tr_lin_silu_approx_err=err_stats(trlsa_pt, ref_silu15),
        gp_plain_ms=m_gpp,
        gp_sig_ms=m_gps,
        gp_sep_sig_ms=m_gpss,
        gp_sig_err=err_stats(gps_pt, ref_sig10, gpss_pt),
        go_mul_sig_ms=m_gms,
        go_mul_plain_ms=m_gmp,
    )
    print("FAM1 " + json.dumps(res, indent=1), flush=True)


def run_fam2(dev):
    torch.manual_seed(0)
    ckc = ttnn.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    results = {}
    with during(period=0.5) as clk:
        for K in (1024, 1536):
            x_pt = torch.randn(8, 512, K, dtype=torch.bfloat16)
            w_pt = torch.randn(K, 768, dtype=torch.bfloat16) * 0.04
            g_pt = torch.sigmoid(torch.randn(8, 512, 768, dtype=torch.bfloat16))
            r_pt = torch.randn(8, 512, 768, dtype=torch.bfloat16)
            x = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            w = ttnn.from_torch(w_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            g = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            r = ttnn.from_torch(r_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            ref64 = r_pt.double() + g_pt.double() * (x_pt.double() @ w_pt.double())

            # Baseline mm_gres (13, 4, 2, 1, 2) transpose=False
            m0, mn0, o0 = bench(dev, lambda: mm_gres.matmul_gate_add(x, w, None, g, r, (13, 4, 2, 1, 2), (12, 10), ckc, transpose=False))
            base_pt = ttnn.to_torch(o0)
            ttnn.deallocate(o0)

            rows = [dict(name="base_13_4_2_1_2", med_ms=m0, min_ms=mn0, **err_stats(base_pt, ref64, base_pt))]

            # Stock ttnn.linear DRAM vs L1 (for comparison ceiling!)
            ml_d, mnl_d, ol_d = bench(dev, lambda: ttnn.linear(x, w, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN))
            ttnn.deallocate(ol_d)
            ml_l, mnl_l, ol_l = bench(dev, lambda: ttnn.linear(x, w, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG))
            ttnn.deallocate(ol_l)
            rows.append(dict(name="ttnn_linear_DRAM", med_ms=ml_d, min_ms=mnl_d))
            rows.append(dict(name="ttnn_linear_L1", med_ms=ml_l, min_ms=mnl_l))

            # Sweep mm_gres configs
            cfgs = [
                ("14_4_2_2_2_t0", (14, 4, 2, 2, 2), False),
                ("13_8_2_1_2_t0", (13, 8, 2, 1, 2), False),
                ("14_8_2_2_2_t0", (14, 8, 2, 2, 2), False),
                ("8_4_2_2_2_t0",  (8, 4, 2, 2, 2), False),
                ("8_8_2_2_2_t0",  (8, 8, 2, 2, 2), False),
                ("4_4_2_2_2_t0",  (4, 4, 2, 2, 2), False),
                ("4_8_2_2_2_t0",  (4, 8, 2, 2, 2), False),
                ("4_16_2_2_2_t0", (4, 16, 2, 2, 2), False),
                ("2_8_2_2_2_t0",  (2, 8, 2, 2, 2), False),
                ("2_16_2_2_2_t0", (2, 16, 2, 2, 2), False),
                ("13_4_2_1_2_t0_L1out", (13, 4, 2, 1, 2), False),
            ]
            for nm, cfg, tr in cfgs:
                mc = ttnn.L1_MEMORY_CONFIG if nm.endswith("L1out") else ttnn.DRAM_MEMORY_CONFIG
                try:
                    m, mn, o = bench(dev, lambda cfg=cfg, tr=tr, mc=mc: mm_gres.matmul_gate_add(x, w, None, g, r, cfg, (12, 10), ckc, memory_config=mc, transpose=tr))
                    pt = ttnn.to_torch(o)
                    ttnn.deallocate(o)
                    rows.append(dict(name=nm, med_ms=m, min_ms=mn, **err_stats(pt, ref64, base_pt)))
                except Exception as e:
                    rows.append(dict(name=nm, err=str(e)[:120]))

            for t in (x, w, g, r):
                ttnn.deallocate(t)
            results[f"K{K}"] = rows
    print("FAM2 " + json.dumps(dict(clock=clk.line(), results=results), indent=1), flush=True)


def run_fam3(dev):
    torch.manual_seed(0)
    B, H, S, P = 8, 16, 512, 64
    qkv_pt = torch.randn(B, 1, S, 3 * H * P, dtype=torch.bfloat16) * 0.2
    mask_pt = torch.randn(B, H, S, S, dtype=torch.bfloat16) * 0.5
    qkv = ttnn.from_torch(qkv_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    mask = ttnn.from_torch(mask_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # fp64 reference
    q_r, k_r, v_r = [t.reshape(B, S, H, P).permute(0, 2, 1, 3).double() for t in qkv_pt.squeeze(1).chunk(3, dim=-1)]
    sc = (q_r @ k_r.transpose(-2, -1) + mask_pt.double()) * (48.0 ** -0.5)
    p = torch.softmax(sc, dim=-1)
    ref64 = (p @ v_r).permute(0, 2, 1, 3).reshape(B, 1, S, H * P)

    ckc_h4 = T._SDPA32_CKC
    ckc_h2 = T._DIT_QKVF_CKC

    sdpa_rows = []
    base_pt = None
    with during(period=0.5) as clk:
        configs = [
            ("base_q256_k256_h4_box", 256, 256, ckc_h4, True, False, False, False),
            ("q256_k256_h4_box_mp",   256, 256, ckc_h4, True, True,  False, False),
            ("q256_k256_h4_box_kvr",  256, 256, ckc_h4, True, False, True,  False),
            ("q256_k256_h2_box",      256, 256, ckc_h2, True, False, False, False),
            ("q128_k256_h4_box",      128, 256, ckc_h4, True, False, False, False),
            ("q128_k256_h4_box_kvr",  128, 256, ckc_h4, True, False, True,  False),
            ("q128_k512_h4_box",      128, 512, ckc_h4, True, False, False, False),
            ("q128_k512_h4_box_mp",   128, 512, ckc_h4, True, True,  False, False),
            ("q64_k512_h4_box",        64, 512, ckc_h4, True, False, False, False),
            ("q64_k512_h4_box_kvr",    64, 512, ckc_h4, True, False, True,  False),
            ("q64_k512_h2_box_kvr",    64, 512, ckc_h2, True, False, True,  False),
            ("q32_k512_h4_box_kvr",    32, 512, ckc_h4, True, False, True,  False),
            ("q256_k512_h4_box",      256, 512, ckc_h4, True, False, False, False),
            ("q256_k256_h4_box_expa", 256, 256, ckc_h4, True, False, False, True),
        ]
        for nm, qc, kc, ckc, use_box, mp, kvr, expa in configs:
            boxes = SG.box_split(B, H, S // qc, 120)[1] if use_box else None
            try:
                def run_s(qc=qc, kc=kc, ckc=ckc, boxes=boxes, mp=mp, kvr=kvr, expa=expa):
                    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, S, H * P]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
                    SG.sdpa(dev, qkv, qkv, qkv, mask, out, qc, kc, (12, 10), ckc, 48.0 ** -0.5,
                            qkv_fused=H, boxes=boxes, mask_preload=mp, kv_resident=kvr, exp_approx_mode=expa)
                    return out
                m, mn, o = bench(dev, run_s)
                pt = ttnn.to_torch(o)
                ttnn.deallocate(o)
                if base_pt is None:
                    base_pt = pt
                sdpa_rows.append(dict(name=nm, med_ms=m, min_ms=mn, **err_stats(pt, ref64, base_pt)))
            except Exception as e:
                sdpa_rows.append(dict(name=nm, err=str(e)[:120]))

        # Also probe atom_to_token_normed matmul alternatives
        a_pt = torch.randn(8, 4480, 768, dtype=torch.bfloat16)
        # realistic 1-hot atom_to_token_normed
        idx = (torch.arange(4480) * 512 // 4480).clamp(max=511)
        m_a2t = torch.zeros(8, 4480, 512, dtype=torch.bfloat16)
        for b in range(8):
            m_a2t[b, torch.arange(4480), idx] = 1.0 / 8.75
        a_tt = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        m_tt = ttnn.from_torch(m_a2t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        mt_tt = ttnn.from_torch(m_a2t.transpose(1, 2).contiguous(), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        ckc_mm = ttnn.BlackholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                   fp32_dest_acc_en=True, packer_l1_acc=True)

        def a2t_base():
            y = ttnn.matmul(a_tt, m_tt, transpose_a=True, compute_kernel_config=ckc_mm)
            p = ttnn.permute(y, (0, 2, 1))
            ttnn.deallocate(y)
            return p
        m_a0, _, o_a0 = bench(dev, a2t_base); a0_pt = ttnn.to_torch(o_a0); ttnn.deallocate(o_a0)

        def a2t_left():
            return ttnn.matmul(mt_tt, a_tt, compute_kernel_config=ckc_mm)
        m_a1, _, o_a1 = bench(dev, a2t_left); a1_pt = ttnn.to_torch(o_a1); ttnn.deallocate(o_a1)

        def a2t_left_grid():
            return ttnn.matmul(mt_tt, a_tt, compute_kernel_config=ckc_mm, core_grid=T.CORE_GRID_MAIN)
        m_a2, _, o_a2 = bench(dev, a2t_left_grid); a2_pt = ttnn.to_torch(o_a2); ttnn.deallocate(o_a2)

        for t in (qkv, mask, a_tt, m_tt, mt_tt):
            ttnn.deallocate(t)

    ref_a2t = m_a2t.transpose(1, 2).double() @ a_pt.double()
    a2t = dict(
        base_ms=m_a0,
        left_ms=m_a1,
        left_grid_ms=m_a2,
        left_err=err_stats(a1_pt, ref_a2t, a0_pt),
        left_grid_err=err_stats(a2_pt, ref_a2t, a0_pt),
    )
    print("FAM3 " + json.dumps(dict(clock=clk.line(), sdpa=sdpa_rows, a2t=a2t), indent=1), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fam1", "fam2", "fam3"), required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = T.get_device()
    if a.mode == "fam1":
        run_fam1(dev)
    elif a.mode == "fam2":
        run_fam2(dev)
    else:
        run_fam3(dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
