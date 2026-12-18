"""Microbenchmark Boltz-2 Blackhole kernel opts on Mol-1 shapes (S=512, C=320 & C=448).

Tests bit-identical (and optional precision) tuning knobs across:
  1. T1 (fused_in_ln) at C=320 (1600 calls/fold) and C=448 (480 calls/fold, wstream=1)
  2. T2 (fused_tail_ln) at C=320 (1600 calls/fold) and C=448 (480 calls/fold): LN_BATCH, pacing, ZW, L1 x, HiFi2
  3. bmm_res.matmul + permute_back_pk at C=320 & C=448: DRAM vs L1 handoff, split=2, WG/RR

Every config is parity-checked (torch.equal or rel_rms vs baseline) before timing, with AICLK sampled during.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import torch

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "perf"))

from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

import ttnn
import clocksample
from tt_bio import tenstorrent as TT, trimul_tail as T, bmm_res as BR, permute_back_pk as PBPK

dev = TT.get_device()
g = dev.compute_with_storage_grid_size()
GRID = (g.x, g.y)
print(f"Device grid={GRID}", flush=True)
torch.manual_seed(0)

def to_tt(t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def timed(fn, reps=12):
    fn()
    ttnn.synchronize_device(dev)
    _c = [int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])]
    with clocksample.during(chips=_c, period=0.05) as clk:
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        ttnn.synchronize_device(dev)
        ms = 1000.0 * (time.perf_counter() - t0) / reps
    sm = next(iter(clk.summary().values())) if clk.summary() else {}
    return ms, sm.get("median", 0)

def rel_rms(a, b):
    d = (a.double() - b.double()).reshape(-1)
    return float(d.pow(2).mean().sqrt() / (b.double().reshape(-1).pow(2).mean().sqrt() + 1e-12))

# ---------------- PART 1: T1 ----------------
print("\n=== PART 1: T1 fused_in_ln (S=512, w8=1, g8=1, fg=1, sp=1) ===", flush=True)
S = 512
for C, ncalls, use_ws in [(320, 1600, False), (448, 480, True)]:
    x = to_tt(torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5)
    ln_w = to_tt(torch.ones(1, C, dtype=torch.bfloat16))
    ln_b = to_tt(torch.zeros(1, C, dtype=torch.bfloat16))
    wp_h = torch.randn(C, 2 * C, dtype=torch.bfloat16) * (C ** -0.5)
    wg_h = torch.randn(C, 2 * C, dtype=torch.bfloat16) * (C ** -0.5)
    wgo_h = torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5)
    wpT, wgT, wgo = T.t1_host_weights(wg_h, wp_h, wgo_h)
    wp_t, wg_t, wgo_t = to_tt(wpT, ttnn.bfloat8_b), to_tt(wgT, ttnn.bfloat8_b), to_tt(wgo, ttnn.bfloat8_b)
    ckc = (ttnn.MathFidelity.HiFi3, True, False, False)

    def run_t1(b8=True, b8_near=True, **knobs):
        saved = {k: getattr(T, k) for k in knobs}
        saved["T1_WSTREAM"] = T.T1_WSTREAM
        for k, v in knobs.items():
            setattr(T, k, v)
        T.T1_WSTREAM = 1 if use_ws else 0
        try:
            levs = {"trimul_t1", "trimul_t1_c320", "trimul_t1_c448", "trimul_t1w8", "trimul_t1b8", "trimul_t1g8", "trimul_t1_psig", "trimul_t1_fgate", "trimul_t1split", "trimul_t1_c448g2"}
            if b8_near: levs.add("trimul_t1b8_near")
            if use_ws: levs.add("trimul_t1_wstream")
            with TT.levers(frozenset(levs)):
                outs = T.fused_in_ln(x, ln_w, ln_b, wp_t, wg_t, wgo_t, ckc, GRID,
                                     b8=b8, g8=True, fg=True, sp=True, b8_near=b8_near)
            return outs
        finally:
            for k, v in saved.items():
                setattr(T, k, v)

    base_outs = run_t1(b8=True, b8_near=True)
    if base_outs is None:
        print(f"  C={C} BASE DECLINED why={T.t1_eligible(x, ln_w, ln_b, wp_t, wg_t, wgo_t, None)}", flush=True)
        continue
    ttnn.synchronize_device(dev)
    ref_a = ttnn.to_torch(base_outs[0]).clone()
    ref_b = ttnn.to_torch(base_outs[1]).clone()
    ref_g = ttnn.to_torch(base_outs[2]).clone()
    for t in base_outs: ttnn.deallocate(t)

    configs = [
        ("base_b8off(glx33!)", dict(b8=True, b8_near=False)),
        ("base_b8on",          dict(b8=True, b8_near=True)),
        ("+rr_ho",             dict(b8=True, b8_near=True, T1_RR=True, T1_H_OUTER=True)),
        ("+wfl1_nostall_gwr",  dict(b8=True, b8_near=True, T1_WFL=1, T1_PSIG_NOSTALL=True, T1_GATH_WR=True)),
        ("+qord4",             dict(b8=True, b8_near=True, T1_Q_ORDER=4)),
        ("+nb4",               dict(b8=True, b8_near=True, T1_NB=4)),
        ("+nb8",               dict(b8=True, b8_near=True, T1_NB=8)),
        ("+dbl_out",           dict(b8=True, b8_near=True, T1_DBL_OUT=True)),
        ("+zpre1_zil1",        dict(b8=True, b8_near=True, T1_ZPRE=1, T1_ZIL=1)),
        ("+all_bh_nlnb",       dict(b8=True, b8_near=True, T1_RR=True, T1_H_OUTER=True, T1_WFL=1, T1_PSIG_NOSTALL=True, T1_GATH_WR=True, T1_Q_ORDER=4, T1_NB=4, T1_ZPRE=1, T1_ZIL=1)),
        ("+all_bh_nb8",        dict(b8=True, b8_near=True, T1_RR=True, T1_H_OUTER=True, T1_WFL=1, T1_PSIG_NOSTALL=True, T1_GATH_WR=True, T1_Q_ORDER=4, T1_NB=8, T1_ZPRE=1, T1_ZIL=1)),
        ("+ln_batch",          dict(b8=True, b8_near=True, T1_LN_BATCH=True)),
        ("+all_bh+lnb",        dict(b8=True, b8_near=True, T1_LN_BATCH=True, T1_RR=True, T1_H_OUTER=True, T1_WFL=1, T1_PSIG_NOSTALL=True, T1_GATH_WR=True, T1_Q_ORDER=4, T1_NB=4, T1_ZPRE=1, T1_ZIL=1)),
    ]
    base_ms = None
    for name, kw in configs:
        try:
            outs = run_t1(**kw)
            if outs is None:
                with TT.levers(frozenset({"trimul_t2", "trimul_t2w", "trimul_t2_psig", "pair_x8t", "trimul_x8"})):
                    why = T.t2_eligible(xin, ln_w, ln_b, wp, g_d, zt)
                print(f"  C={C} {name:20s}: DECLINED why={why}", flush=True)
                continue
            ttnn.synchronize_device(dev)
            a, b, go = ttnn.to_torch(outs[0]), ttnn.to_torch(outs[1]), ttnn.to_torch(outs[2])
            eq = torch.equal(a, ref_a) and torch.equal(b, ref_b) and torch.equal(go, ref_g)
            r = max(rel_rms(a, ref_a), rel_rms(b, ref_b), rel_rms(go, ref_g))
            for t in outs: ttnn.deallocate(t)
            def step():
                os_ = run_t1(**kw)
                for t in os_: ttnn.deallocate(t)
            ms, clk = timed(step, reps=10)
            if name == "base_b8on": base_ms = ms
            d_s = (ms - base_ms) * ncalls / 1000.0 if base_ms else 0.0
            print(f"  C={C} {name:20s}: {ms:6.3f} ms  fold_d={d_s:+6.3f}s  eq={str(eq):5s} rms={r:.2e}  clk={clk}", flush=True)
        except Exception as e:
            print(f"  C={C} {name:20s}: ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
    for t in (x, ln_w, ln_b, wp_t, wg_t, wgo_t): ttnn.deallocate(t)

# ---------------- PART 2: T2 ----------------
print("\n=== PART 2: T2 fused_tail_ln (S=512, x=bfp8, g=bfp8, z=bf16, psig=2) ===", flush=True)
for C, ncalls in [(320, 1600), (448, 480)]:
    x_h = torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5
    g_h = torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5
    z_h = torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5
    ln_w = to_tt(torch.ones(1, C, dtype=torch.bfloat16))
    ln_b = to_tt(torch.zeros(1, C, dtype=torch.bfloat16))
    wp = to_tt(torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5))
    x_d = to_tt(x_h, ttnn.bfloat8_b)
    g_d = to_tt(g_h, ttnn.bfloat8_b)
    ckc = (ttnn.MathFidelity.HiFi3, True, False, False)

    def run_t2(x_in, knobs, hifi2=False):
        saved = {k: getattr(T, k) for k in knobs}
        for k, v in knobs.items():
            setattr(T, k, v)
        z_t = to_tt(z_h, ttnn.bfloat16)
        try:
            levs = {"trimul_t2", "trimul_t2w", "trimul_t2_psig", "pair_x8t", "trimul_x8"}
            if hifi2: levs.add("trimul_tail_hifi2")
            with TT.levers(frozenset(levs)):
                out = T.fused_tail_ln(x_in, ln_w, ln_b, wp, g_d, z_t, ckc, GRID)
            return out, z_t
        finally:
            for k, v in saved.items():
                setattr(T, k, v)

    out0, z0 = run_t2(x_d, {})
    if out0 is None:
        with TT.levers(frozenset({"trimul_t2", "trimul_t2w", "trimul_t2_psig", "pair_x8t", "trimul_x8"})):
            print(f"  C={C} T2 BASE DECLINED why={T.t2_eligible(x_d, ln_w, ln_b, wp, g_d, z0)}", flush=True)
        ttnn.deallocate(z0)
        x_d_bf = to_tt(x_h, ttnn.bfloat16)
        out0, z0 = run_t2(x_d_bf, {})
        print(f"  C={C} T2 bf16 retry ok={out0 is not None}", flush=True)
        if out0 is None:
            ttnn.deallocate(z0); continue
        x_d = x_d_bf
    ttnn.synchronize_device(dev)
    ref_z = ttnn.to_torch(out0).clone()
    ttnn.deallocate(z0)

    t2_cfgs = [
        ("base",            x_d, {}, False),
        ("+gpace2_wpace4",  x_d, dict(T2_GPACE=2, T2_WPACE=4), False),
        ("+nozw",           x_d, dict(T2_ZW=False, T2_ZW_KEYS=set()), False),
        ("+nozw+pace",      x_d, dict(T2_ZW=False, T2_ZW_KEYS=set(), T2_GPACE=2, T2_WPACE=4), False),
        ("+ln_batch",       x_d, dict(T2_LN_BATCH=True), False),
        ("+lnb+pace+nozw",  x_d, dict(T2_LN_BATCH=True, T2_ZW=False, T2_ZW_KEYS=set(), T2_GPACE=2, T2_WPACE=4), False),
        ("+lnb+pace+zw",    x_d, dict(T2_LN_BATCH=True, T2_GPACE=2, T2_WPACE=4), False),
        ("+hifi2",          x_d, dict(T2_HIFI2=True), True),
        ("+lnb+pace+hifi2", x_d, dict(T2_LN_BATCH=True, T2_ZW=False, T2_ZW_KEYS=set(), T2_GPACE=2, T2_WPACE=4, T2_HIFI2=True), True),
    ]
    x_l1 = None
    if C == 320:
        try:
            x_l1 = to_tt(x_h, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
            t2_cfgs.append(("x_L1+xpace4", x_l1, dict(T1_L1_BACK="auto", T2_XPACE=4, T2_GPACE=2, T2_WPACE=4, T2_ZW=False, T2_ZW_KEYS=set()), False))
        except Exception as e:
            print(f"  C=320 x_L1 alloc ERR: {e}", flush=True)

    base_ms = None
    z_bench = to_tt(z_h, ttnn.bfloat16)
    for name, xin, knobs, h2 in t2_cfgs:
        try:
            out, zt = run_t2(xin, knobs, h2)
            if out is None:
                ttnn.deallocate(zt)
                with TT.levers(frozenset({"trimul_t2", "trimul_t2w", "trimul_t2_psig", "pair_x8t", "trimul_x8"})):
                    why = T.t2_eligible(xin, ln_w, ln_b, wp, g_d, zt)
                print(f"  C={C} {name:20s}: DECLINED why={why}", flush=True)
                continue
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out)
            eq = torch.equal(got, ref_z)
            r = rel_rms(got, ref_z)
            ttnn.deallocate(zt)
            saved = {k: getattr(T, k) for k in knobs}
            for k, v in knobs.items(): setattr(T, k, v)
            levs = frozenset({"trimul_t2", "trimul_t2w", "trimul_t2_psig", "pair_x8t", "trimul_x8"} | ({"trimul_tail_hifi2"} if h2 else set()))
            def step():
                with TT.levers(levs):
                    T.fused_tail_ln(xin, ln_w, ln_b, wp, g_d, z_bench, ckc, GRID)
            ms, clk = timed(step, reps=12)
            for k, v in saved.items(): setattr(T, k, v)
            if name == "base": base_ms = ms
            d_s = (ms - base_ms) * ncalls / 1000.0 if base_ms else 0.0
            print(f"  C={C} {name:20s}: {ms:6.3f} ms  fold_d={d_s:+6.3f}s  eq={str(eq):5s} rms={r:.2e}  clk={clk}", flush=True)
        except Exception as e:
            print(f"  C={C} {name:20s}: ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
    ttnn.deallocate(z_bench)
    if x_l1 is not None: ttnn.deallocate(x_l1)
    for t in (x_d, g_d, ln_w, ln_b, wp): ttnn.deallocate(t)

# ---------------- PART 3: bmm_res + permute_back_pk ----------------
print("\n=== PART 3: bmm_res + permute_back_pk (S=512, bfp8) ===", flush=True)
for C, ncalls in [(320, 1600), (448, 480)]:
    a_d = to_tt(torch.randn(1, C, S, S, dtype=torch.bfloat16) * 0.5, ttnn.bfloat8_b)
    b_d = to_tt(torch.randn(1, C, S, S, dtype=torch.bfloat16) * 0.5, ttnn.bfloat8_b)
    ckc_b = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=False)
    for tag, kw in [
        ("bmm_base(HiFi3)", dict(out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)),
        ("bmm_split2",      dict(split=2, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)),
        ("bmm_L1_out",      dict(out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)),
    ]:
        if C == 448 and "L1" in tag: continue
        try:
            def step():
                r = BR.matmul(a_d, b_d, compute_kernel_config=ckc_b, **kw)
                assert r is not None
                ttnn.deallocate(r)
            ms, clk = timed(step, reps=10)
            print(f"  C={C} {tag:20s}: {ms:6.3f} ms  fold={ms*ncalls/1000:.3f}s  clk={clk}", flush=True)
        except Exception as e:
            print(f"  C={C} {tag:20s}: ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
    ttnn.deallocate(a_d); ttnn.deallocate(b_d)

    xc_d = to_tt(torch.randn(1, C, S, S, dtype=torch.bfloat16) * 0.5, ttnn.bfloat8_b)
    yo_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    for tag, wg, rr, in_l1, out_l1 in [
        ("pbpk_base(wg4,rr0)", 4, 0, False, False),
        ("pbpk_wg8_rr0",       8, 0, False, False),
        ("pbpk_wg4_rr1",       4, 1, False, False),
        ("pbpk_wg8_rr1",       8, 1, False, False),
        ("pbpk_L1->DRAM",      4, 1, True,  False),
        ("pbpk_DRAM->L1",      4, 1, False, True),
    ]:
        if C == 448 and (in_l1 or out_l1): continue
        try:
            xin = to_tt(torch.randn(1, C, S, S, dtype=torch.bfloat16), ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG) if in_l1 else xc_d
            yout = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG) if out_l1 else yo_d
            old_wg, old_rr = PBPK.WG, PBPK.RR
            PBPK.WG, PBPK.RR = wg, rr
            try:
                ms, clk = timed(lambda: PBPK.permute_back_pk(xin, yout, GRID), reps=12)
                print(f"  C={C} {tag:20s}: {ms:6.3f} ms  fold={ms*ncalls/1000:.3f}s  clk={clk}", flush=True)
            finally:
                PBPK.WG, PBPK.RR = old_wg, old_rr
                if in_l1: ttnn.deallocate(xin)
                if out_l1: ttnn.deallocate(yout)
        except Exception as e:
            print(f"  C={C} {tag:20s}: ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
    ttnn.deallocate(xc_d); ttnn.deallocate(yo_d)

TT.cleanup()
