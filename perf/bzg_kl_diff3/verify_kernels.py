#!/usr/bin/env python3
"""Parallel hardware verification + timing for bzg-kl-diff3's 3 kernel targets on .33.

Modes:
  --mode mm_gres : Target A (mm_gres no-bias + single-burst prefetch + block sweep + fp32/multi-block check)
  --mode ew      : Target B (dit_ew_f32 all 4 modes: fp64 accuracy/bias, timing vs stock, trace replay)
  --mode adaln   : Target C (adaln_m5 bf16->L1: fp64 accuracy/bias, timing vs stock, fp32 check, trace replay)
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
from tt_bio import adaln_m5, dit_ew_f32, mm_gres
from tt_bio.addcmul_at import addcmul_at


def bench(dev, fn, n_warm=5, n_rep=40, free_out=True):
    for _ in range(n_warm):
        out = fn()
        if free_out and isinstance(out, ttnn.Tensor):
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
        elif free_out and isinstance(out, ttnn.Tensor):
            ttnn.deallocate(out)
    return round(statistics.median(ts), 4), round(min(ts), 4), out_last


def err_f64(a: torch.Tensor, ref64: torch.Tensor, base: torch.Tensor | None = None):
    af = a.float().double()
    diff = af - ref64
    ad = diff.abs()
    ref_bf16 = ref64.float().bfloat16()
    res = dict(
        max_abs=round(float(ad.max()), 6),
        mean_abs=round(float(ad.mean()), 6),
        bias=round(float(diff.mean()), 7),
        rel_l2=round(float(ad.norm() / (ref64.norm() + 1e-12)), 6),
        pct_eq_f64_bf16=round(100.0 * float((a == ref_bf16).float().mean()), 3),
    )
    if base is not None:
        res["bit_exact_vs_base"] = bool(torch.equal(a, base))
        res["max_vs_base"] = round(float((a.float() - base.float()).abs().max()), 6)
    return res


def test_mm_gres(dev):
    torch.manual_seed(0)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    res = {}
    with during(period=0.5) as clk:
        for K in (1024, 1536):
            x_pt = torch.randn(8, 512, K, dtype=torch.bfloat16)
            w_pt = torch.randn(K, 768, dtype=torch.bfloat16) * 0.04
            g_wide_pt = torch.sigmoid(torch.randn(8, 512, 1536, dtype=torch.bfloat16))
            g_pt = g_wide_pt[..., 768:]
            r_pt = torch.randn(8, 512, 768, dtype=torch.bfloat16)
            z_pt = torch.zeros(1, 768, dtype=torch.bfloat16)

            x = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            w = ttnn.from_torch(w_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            gw = ttnn.from_torch(g_wide_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            r = ttnn.from_torch(r_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            zb = ttnn.from_torch(z_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            win = (gw, 768, 768, None)
            ref64 = r_pt.double() + g_pt.double() * (x_pt.double() @ w_pt.double())

            # FUSE_BIAS with zero bias = old behavior reference
            mb, mnb, ob = bench(dev, lambda: mm_gres.matmul_gate_add(x, w, zb, win, r, (13, 4, 2, 1, 2), (12, 10), ckc, transpose=False))
            base_pt = ttnn.to_torch(ob); ttnn.deallocate(ob)
            rows = [dict(name="old_bias0_13_4_2_1_2", med_ms=mb, min_ms=mnb, **err_f64(base_pt, ref64, base_pt))]

            # Stock ttnn.linear comparison
            ml, mnl, ol = bench(dev, lambda: ttnn.linear(x, w, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN))
            ttnn.deallocate(ol)
            rows.append(dict(name="ttnn_linear_DRAM", med_ms=ml, min_ms=mnl))

            # New no-bias + prefetched single-burst configs
            for nm, cfg, tr in [
                ("nobias_13_4_2_1_2_t0", (13, 4, 2, 1, 2), False),
                ("nobias_14_4_2_2_2_t0", (14, 4, 2, 2, 2), False),
                ("nobias_14_8_2_2_2_t0", (14, 8, 2, 2, 2), False),
                ("nobias_13_8_2_1_2_t0", (13, 8, 2, 1, 2), False),
                ("nobias_8_4_2_2_2_t0",  (8, 4, 2, 2, 2), False),
                ("nobias_4_4_3_1_3_t1",  (4, 4, 3, 1, 3), True),
            ]:
                try:
                    m, mn, o = bench(dev, lambda cfg=cfg, tr=tr: mm_gres.matmul_gate_add(x, w, None, win, r, cfg, (12, 10), ckc, transpose=tr))
                    pt = ttnn.to_torch(o); ttnn.deallocate(o)
                    rows.append(dict(name=nm, med_ms=m, min_ms=mn, **err_f64(pt, ref64, base_pt)))
                except Exception as e:
                    rows.append(dict(name=nm, err=str(e)[:120]))

            for t in (x, w, gw, r, zb):
                ttnn.deallocate(t)
            res[f"K{K}"] = rows

        # Regression check: fp32 residual (MM_GRES_FP32) + multi-block
        x_pt = torch.randn(2, 512, 1024, dtype=torch.bfloat16)
        w_pt = torch.randn(1024, 768, dtype=torch.bfloat16) * 0.04
        g_pt = torch.sigmoid(torch.randn(1, 512, 768, dtype=torch.bfloat16))
        r_pt = torch.randn(2, 512, 768, dtype=torch.float32)
        x = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        w = ttnn.from_torch(w_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        g = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        r = ttnn.from_torch(r_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, device=dev)
        o32 = mm_gres.matmul_gate_add(x, w, None, g, r, (4, 4, 3, 1, 3), (12, 10), ckc, transpose=True)
        ttnn.synchronize_device(dev)
        o32_pt = ttnn.to_torch(o32)
        ref32 = r_pt.double() + g_pt.double() * (x_pt.double() @ w_pt.double())
        d32 = (o32_pt.double() - ref32).abs()
        res["fp32_check"] = dict(max_abs=round(float(d32.max()), 6), rel_l2=round(float(d32.norm() / ref32.norm()), 6))
        for t in (x, w, g, r, o32):
            ttnn.deallocate(t)
    print("MM_GRES " + json.dumps(dict(clock=clk.line(), results=res), indent=1), flush=True)


def test_ew(dev):
    torch.manual_seed(0)
    res = {}
    with during(period=0.5) as clk:
        # 1) SIGMOID [8, 512, 1536] L1
        x_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16) * 2.5
        ref_sig = torch.sigmoid(x_pt.double())
        x0 = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        ms_s, mns_s, os_s = bench(dev, lambda: ttnn.sigmoid(x0, memory_config=ttnn.L1_MEMORY_CONFIG))
        stock_sig = ttnn.to_torch(os_s); ttnn.deallocate(os_s)

        # Correctness of dit_ew_f32.sigmoid_inplace on fresh copy
        x_c = ttnn.from_torch(x_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        dit_ew_f32.sigmoid_inplace(x_c); ttnn.synchronize_device(dev)
        our_sig = ttnn.to_torch(x_c)
        # Timing of dit_ew_f32.sigmoid_inplace (in-place on x_c)
        mo_s, mno_s, _ = bench(dev, lambda: dit_ew_f32.sigmoid_inplace(x_c), free_out=False)
        ttnn.deallocate(x0); ttnn.deallocate(x_c)
        res["sigmoid_8x512x1536"] = dict(
            stock_ms=ms_s, our_ms=mo_s, our_min_ms=mno_s, speedup=round(ms_s / mo_s, 2),
            stock_err=err_f64(stock_sig, ref_sig),
            our_err=err_f64(our_sig, ref_sig, stock_sig),
        )

        # 2) MUL_SIGMOID [8, 512, 1024] L1
        a_pt = torch.randn(8, 512, 1024, dtype=torch.bfloat16)
        g_pt = torch.randn(8, 512, 1024, dtype=torch.bfloat16) * 2.5
        ref_ms = a_pt.double() * torch.sigmoid(g_pt.double())
        a0 = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        g0 = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        ms_ms, _, os_ms = bench(dev, lambda: ttnn.multiply(a0, g0, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=ttnn.L1_MEMORY_CONFIG))
        stock_ms = ttnn.to_torch(os_ms); ttnn.deallocate(os_ms)
        ms_msi, _, _ = bench(dev, lambda: ttnn.multiply_(a0, g0, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]), free_out=False)

        a_c = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        dit_ew_f32.mul_sigmoid_inplace(a_c, g0); ttnn.synchronize_device(dev)
        our_ms = ttnn.to_torch(a_c)
        mo_ms, mno_ms, _ = bench(dev, lambda: dit_ew_f32.mul_sigmoid_inplace(a_c, g0), free_out=False)
        ttnn.deallocate(a0); ttnn.deallocate(g0); ttnn.deallocate(a_c)
        res["mul_sigmoid_8x512x1024"] = dict(
            stock_oop_ms=ms_ms, stock_inp_ms=ms_msi, our_ms=mo_ms, our_min_ms=mno_ms,
            speedup_vs_inp=round(ms_msi / mo_ms, 2),
            stock_err=err_f64(stock_ms, ref_ms),
            our_err=err_f64(our_ms, ref_ms, stock_ms),
        )

        # 3) SWIGLU3 [8, 512, 1536] L1 (replaces BOTH multiply_(SILU) AND multiply_(a_b)!)
        a_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16)
        b_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16)
        g_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16) * 2.5
        ref_sw3 = a_pt.double() * b_pt.double() * torch.nn.functional.silu(g_pt.double())
        a0 = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        b0 = ttnn.from_torch(b_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        g0 = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        # Stock 2-op exact result
        t1 = ttnn.multiply(g0, a0, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=ttnn.L1_MEMORY_CONFIG)
        t2 = ttnn.multiply(t1, b0, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(dev)
        stock_sw3 = ttnn.to_torch(t2); ttnn.deallocate(t1); ttnn.deallocate(t2)
        # Stock 2-op inplace timing
        ms_sw3, _, _ = bench(dev, lambda: (
            ttnn.multiply_(g0, a0, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]),
            ttnn.multiply_(g0, b0),
        ), free_out=False)
        ttnn.deallocate(g0)
        g0 = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

        a_c = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        dit_ew_f32.swiglu3_inplace(a_c, b0, g0); ttnn.synchronize_device(dev)
        our_sw3 = ttnn.to_torch(a_c)
        mo_sw3, mno_sw3, _ = bench(dev, lambda: dit_ew_f32.swiglu3_inplace(a_c, b0, g0), free_out=False)

        # Trace replay bit-exactness check for in-place swiglu3
        a_tr = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        dit_ew_f32.swiglu3_inplace(a_tr, b0, g0)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), a_tr)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        tr_sw3 = ttnn.to_torch(a_tr)
        ttnn.release_trace(dev, tid)
        for t in (a0, b0, g0, a_c, a_tr):
            ttnn.deallocate(t)
        res["swiglu3_8x512x1536"] = dict(
            stock_2op_ms=ms_sw3, our_1op_ms=mo_sw3, our_min_ms=mno_sw3,
            speedup=round(ms_sw3 / mo_sw3, 2),
            trace_exact=bool(torch.equal(tr_sw3, our_sw3)),
            stock_err=err_f64(stock_sw3, ref_sw3),
            our_err=err_f64(our_sw3, ref_sw3, stock_sw3),
        )

        # 4) MUL_SILU [8, 140, 32, 256] L1 (atom transition)
        a_pt = torch.randn(8, 140, 32, 256, dtype=torch.bfloat16)
        g_pt = torch.randn(8, 140, 32, 256, dtype=torch.bfloat16) * 2.5
        ref_si = a_pt.double() * torch.nn.functional.silu(g_pt.double())
        a0 = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        g0 = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        t1 = ttnn.multiply(g0, a0, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(dev); stock_si = ttnn.to_torch(t1); ttnn.deallocate(t1)
        ms_si, _, _ = bench(dev, lambda: ttnn.multiply_(g0, a0, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]), free_out=False)
        ttnn.deallocate(g0)
        g0 = ttnn.from_torch(g_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        a_c = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        dit_ew_f32.mul_silu_inplace(a_c, g0); ttnn.synchronize_device(dev)
        our_si = ttnn.to_torch(a_c)
        mo_si, mno_si, _ = bench(dev, lambda: dit_ew_f32.mul_silu_inplace(a_c, g0), free_out=False)
        for t in (a0, g0, a_c):
            ttnn.deallocate(t)
        res["mul_silu_atom_8x140x32x256"] = dict(
            stock_inp_ms=ms_si, our_ms=mo_si, our_min_ms=mno_si,
            speedup=round(ms_si / mo_si, 2),
            stock_err=err_f64(stock_si, ref_si),
            our_err=err_f64(our_si, ref_si, stock_si),
        )
    print("DIT_EW_F32 " + json.dumps(dict(clock=clk.line(), results=res), indent=1), flush=True)


def test_adaln(dev):
    torch.manual_seed(0)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    res = {}
    with during(period=0.5) as clk:
        # 1) B=8 S=512 bf16 DRAM + L1 scale + DRAM shift -> L1 out
        a_pt = torch.randn(8, 512, 768, dtype=torch.bfloat16) * 2.0 + 0.3
        sc_wide_pt = torch.sigmoid(torch.randn(8, 512, 1536, dtype=torch.bfloat16))
        sh_wide_pt = torch.randn(8, 512, 1536, dtype=torch.bfloat16) * 0.5
        a_d = ttnn.from_torch(a_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sc_l = ttnn.from_torch(sc_wide_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        sh_d = ttnn.from_torch(sh_wide_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        for off in (0, 768):
            sc_pt = sc_wide_pt[..., off:off + 768].double()
            sh_pt = sh_wide_pt[..., off:off + 768].double()
            af = a_pt.double()
            mean = af.mean(dim=-1, keepdim=True)
            var = ((af - mean) ** 2).mean(dim=-1, keepdim=True)
            ref64 = sh_pt + ((af - mean) * torch.rsqrt(var + 1e-5)) * sc_pt

            def stock_fn(off=off):
                ln = ttnn.layer_norm(a_d, epsilon=1e-5, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
                out = addcmul_at(sh_d, ln, sc_l, 768, x_off=off, z_off=off, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(ln)
                return out

            ms_st, mns_st, o_st = bench(dev, stock_fn)
            stock_pt = ttnn.to_torch(o_st); ttnn.deallocate(o_st)

            win_sc = (sc_l, off, 768, None)
            win_sh = (sh_d, off, 768, None)
            ms_our, mns_our, o_our = bench(dev, lambda: adaln_m5.adaln(
                a_d, win_sc, win_sh, 1e-5, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG))
            our_pt = ttnn.to_torch(o_our); ttnn.deallocate(o_our)

            res[f"bf16_off{off}"] = dict(
                stock_ms=ms_st, stock_min_ms=mns_st,
                our_ms=ms_our, our_min_ms=mns_our,
                speedup=round(ms_st / ms_our, 2),
                stock_err=err_f64(stock_pt, ref64),
                our_err=err_f64(our_pt, ref64, stock_pt),
            )

        # Trace capture/replay check
        win_sc = (sc_l, 0, 768, None)
        win_sh = (sh_d, 0, 768, None)
        o_eg = adaln_m5.adaln(a_d, win_sc, win_sh, 1e-5, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(dev); eg_pt = ttnn.to_torch(o_eg); ttnn.deallocate(o_eg)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        o_tr = adaln_m5.adaln(a_d, win_sc, win_sh, 1e-5, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        tr_pt = ttnn.to_torch(o_tr)
        ttnn.release_trace(dev, tid); ttnn.deallocate(o_tr)
        res["bf16_trace_exact"] = bool(torch.equal(eg_pt, tr_pt))
        for t in (a_d, sc_l, sh_d):
            ttnn.deallocate(t)

        # 2) Existing fp32 multi-sample regression check (m=5, shared cond)
        a32_pt = torch.randn(5, 512, 768, dtype=torch.float32)
        sc32_pt = torch.sigmoid(torch.randn(1, 512, 1536, dtype=torch.float32))
        sh32_pt = torch.randn(1, 512, 1536, dtype=torch.float32)
        a32 = ttnn.from_torch(a32_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, device=dev)
        sc32 = ttnn.from_torch(sc32_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, device=dev)
        sh32 = ttnn.from_torch(sh32_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, device=dev)
        o32 = adaln_m5.adaln(a32, (sc32, 0, 768, None), (sh32, 0, 768, None), 1e-5, ttnn.float32)
        ttnn.synchronize_device(dev); o32_pt = ttnn.to_torch(o32)
        af = a32_pt.double()
        m32 = af.mean(dim=-1, keepdim=True)
        v32 = ((af - m32) ** 2).mean(dim=-1, keepdim=True)
        ref32 = sh32_pt[..., :768].double() + ((af - m32) * torch.rsqrt(v32 + 1e-5)) * sc32_pt[..., :768].double()
        d32 = (o32_pt.double() - ref32).abs()
        res["fp32_m5_check"] = dict(max_abs=round(float(d32.max()), 6), rel_l2=round(float(d32.norm() / ref32.norm()), 6))
        for t in (a32, sc32, sh32, o32):
            ttnn.deallocate(t)
    print("ADALN_M5 " + json.dumps(dict(clock=clk.line(), results=res), indent=1), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("mm_gres", "ew", "adaln"), required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = T.get_device()
    if a.mode == "mm_gres":
        test_mm_gres(dev)
    elif a.mode == "ew":
        test_ew(dev)
    else:
        test_adaln(dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
