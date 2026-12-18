#!/usr/bin/env python3
"""Micro-benchmark ESMFold2 PairUpdateBlock primitives at [1, 512, 512, 256] on Blackhole.

Synced device timings + in-loop AICLK + numerical comparison (torch.equal, rel_rms vs baseline).
Tests T1 (c_z=256, hidden=256), bmm_res (C=256, S=512), T2cm (c_z=256), pair_swiglu_ws (C=256, H=1024).
"""
from __future__ import annotations
import json, os, statistics, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "perf"))

import torch, ttnn
torch.set_grad_enabled(False)
torch.manual_seed(0)

import clocksample
from tt_bio import tenstorrent as T
from tt_bio import trimul_tail as TT
from tt_bio import bmm_res as BR
from tt_bio import pair_swiglu_ws as WS

dev = T.get_device()
grid = T.COMPUTE_GRID_MAIN
print(f"device grid={grid} arch={T.arch_name()} l1_bank={T._l1_bank_bytes()}", flush=True)

S, C, H_FF = 512, 256, 1024

def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).pow(2).mean().sqrt() / (bf.pow(2).mean().sqrt() + 1e-12))

def dealloc(x):
    if isinstance(x, tuple):
        for t in x:
            if isinstance(t, ttnn.Tensor): ttnn.deallocate(t)
    elif isinstance(x, ttnn.Tensor):
        ttnn.deallocate(x)

def bench(name, fn, iters=80, warm=3):
    for _ in range(warm):
        out = fn()
        dealloc(out)
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.05) as clk:
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
            dealloc(out)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) * 1000.0 / iters
    res = fn()
    ttnn.synchronize_device(dev)
    sclk = clk.summary() if hasattr(clk, "summary") else {}
    aiclk = next(iter(sclk.values())).get("median") if sclk else None
    print(f"  {name:46s} {dt:7.3f} ms  aiclk={aiclk}", flush=True)
    return dt, aiclk, res

def to_tt(x, dtype=ttnn.bfloat16):
    return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)

# =========================================================================
# 1. T1 (fused_in_ln) at [1, 512, 512, 256], c_hidden=256, key=(8, 16, 8)
# =========================================================================
print("\n=== 1. T1 (fused_in_ln, key=(8,16,8), S=512) ===", flush=True)
x_h = torch.randn(1, S, S, C) * 0.5
ln_w_h = torch.ones(1, C)
ln_b_h = torch.zeros(1, C)
g_in_t = torch.randn(C, 2 * C) * 0.05
p_in_t = torch.randn(C, 2 * C) * 0.05
g_out_t = torch.randn(C, C) * 0.05

x_d = to_tt(x_h)
ln_w_d = to_tt(ln_w_h)
ln_b_d = to_tt(ln_b_h)
wpT_h, wgT_h, wgo_h = TT.t1_host_weights(g_in_t, p_in_t, g_out_t)
wpT_b8, wgT_b8, wgo_b8 = (to_tt(t, ttnn.bfloat8_b) for t in (wpT_h, wgT_h, wgo_h))

def _ck(f):
    return ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
ck_hifi2 = _ck(ttnn.MathFidelity.HiFi2)
ck_hifi4 = _ck(ttnn.MathFidelity.HiFi4)
ck_lofi  = _ck(ttnn.MathFidelity.LoFi)

def _ck4(c): return (c.math_fidelity, bool(c.math_approx_mode), bool(c.fp32_dest_acc_en), bool(c.dst_full_sync_en))
def run_t1(ck=ck_hifi2, b8=False, g8=True, fg=False, b8_near=False, levers="trimul_t1,trimul_t1_c256,trimul_t1w8,trimul_t1_psig,trimul_t1g8"):
    with T.lever_scope(levers):
        return TT.fused_in_ln(x_d, ln_w_d, ln_b_d, wpT_b8, wgT_b8, wgo_b8, _ck4(ck), grid,
                              mask=None, eps=1e-5, b8=b8, g8=g8, fg=fg, sp=True, b8_near=b8_near)

def _t1_check(tag, fn, ref_a, ref_b, ref_g):
    dt, clk, out = bench(tag, fn, iters=60)
    if out is None:
        print("    -> DECLINED (None)", flush=True)
        return
    a, b, g = out
    ah, bh, gh = ttnn.to_torch(a), ttnn.to_torch(b), ttnn.to_torch(g)
    eq = torch.equal(ah, ref_a) and torch.equal(bh, ref_b) and torch.equal(gh, ref_g)
    err = max(rel_rms(ah, ref_a), rel_rms(bh, ref_b), rel_rms(gh, ref_g))
    print(f"    -> dtype=({a.dtype},{g.dtype}) eq={eq} rel_rms={err:.5f}", flush=True)
    dealloc(out)

dt0, clk0, ref_out = bench("T1 base (--fast: w8+psig+g8+hifi2)", lambda: run_t1(), iters=60)
ref_a, ref_b, ref_g = (ttnn.to_torch(t) for t in ref_out)
dealloc(ref_out)

for tag, patch in [
    ("T1 +RR", {"T1_RR": True}),
    ("T1 +LN_BATCH", {"T1_LN_BATCH": True}),
    ("T1 +PSIG_NOSTALL", {"T1_PSIG_NOSTALL": True}),
    ("T1 +DBL_OUT", {"T1_DBL_OUT": True}),
    ("T1 +WFL=1", {"T1_WFL": 1}),
    ("T1 +Q_ORDER=1", {"T1_Q_ORDER": 1}),
    ("T1 +Q_ORDER=2", {"T1_Q_ORDER": 2}),
    ("T1 +ZIL=1", {"T1_ZIL": 1}),
    ("T1 +NB=4", {"T1_NB": 4}),
    ("T1 +NB=8", {"T1_NB": 8}),
    ("T1 +ROWS=8", {"T1_ROWS": 8}),
    ("T1 +ROWS=32", {"T1_ROWS": 32}),
    ("T1 +RR+LN_BATCH+WFL+NOSTALL", {"T1_RR": True, "T1_LN_BATCH": True, "T1_WFL": 1, "T1_PSIG_NOSTALL": True}),
    ("T1 +RR+LN_BATCH+WFL+NOSTALL+DBL+Q1", {"T1_RR": True, "T1_LN_BATCH": True, "T1_WFL": 1, "T1_PSIG_NOSTALL": True, "T1_DBL_OUT": True, "T1_Q_ORDER": 1}),
    ("T1 +RR+LN_BATCH+WFL+NOSTALL+NB=8", {"T1_RR": True, "T1_LN_BATCH": True, "T1_WFL": 1, "T1_PSIG_NOSTALL": True, "T1_NB": 8}),
]:
    saved = {k: getattr(TT, k) for k in patch}
    try:
        for k, v in patch.items(): setattr(TT, k, v)
        _t1_check(tag, lambda: run_t1(), ref_a, ref_b, ref_g)
    except Exception as e:
        print(f"  {tag:46s} ERROR: {e}", flush=True)
    finally:
        for k, v in saved.items(): setattr(TT, k, v)

for tag, kw, patch in [
    ("T1 LoFi", dict(ck=ck_lofi), {}),
    ("T1 b8 (default il)", dict(b8=True, b8_near=True), {}),
    ("T1 b8 + ROWS=8", dict(b8=True, b8_near=True), {"T1_ROWS": 8}),
    ("T1 b8 + ROWS=32", dict(b8=True, b8_near=True), {"T1_ROWS": 32}),
    ("T1 b8 + LoFi + ROWS=32", dict(ck=ck_lofi, b8=True, b8_near=True), {"T1_ROWS": 32}),
    ("T1 fgate (add (8,16,8) to T1_FG_KEYS)", dict(fg=True), {"T1_FG_KEYS": TT.T1_FG_KEYS | {(8, 16, 8)}}),
    ("T1 fgate + LoFi", dict(ck=ck_lofi, fg=True), {"T1_FG_KEYS": TT.T1_FG_KEYS | {(8, 16, 8)}}),
]:
    saved = {k: getattr(TT, k) for k in patch}
    try:
        for k, v in patch.items(): setattr(TT, k, v)
        _t1_check(tag, lambda kw=kw: run_t1(**kw), ref_a, ref_b, ref_g)
    except Exception as e:
        print(f"  {tag:46s} ERROR: {e}", flush=True)
    finally:
        for k, v in saved.items(): setattr(TT, k, v)

dealloc((x_d, ln_w_d, ln_b_d, wpT_b8, wgT_b8, wgo_b8))

# =========================================================================
# 2. bmm_res at [1, 256, 512, 512]
# =========================================================================
print("\n=== 2. bmm_res ([1, 256, 512, 512]) ===", flush=True)
a_bf = to_tt(ref_a, ttnn.bfloat16)
b_bf = to_tt(ref_b, ttnn.bfloat16)
a_b8 = to_tt(ref_a, ttnn.bfloat8_b)
b_b8 = to_tt(ref_b, ttnn.bfloat8_b)

_, _, ref_br_out = bench("bmm_res out (tb=1) bf16->bf16 HiFi4 rot=T",
                         lambda: BR.matmul(a_bf, b_bf, ck_hifi4, transpose_b=True, rot=True), iters=80)
ref_br_h = ttnn.to_torch(ref_br_out)
dealloc(ref_br_out)

for tag, fn in [
    ("bmm_res out (tb=1) bf16->bf16 HiFi2 rot=T", lambda: BR.matmul(a_bf, b_bf, ck_hifi2, transpose_b=True, rot=True)),
    ("bmm_res out (tb=1) bf16->bf16 LoFi  rot=T", lambda: BR.matmul(a_bf, b_bf, ck_lofi,  transpose_b=True, rot=True)),
    ("bmm_res out (tb=1) bfp8->bf16 HiFi4 rot=T", lambda: BR.matmul(a_b8, b_b8, ck_hifi4, transpose_b=True, rot=True)),
    ("bmm_res out (tb=1) bfp8->bf16 HiFi2 rot=T", lambda: BR.matmul(a_b8, b_b8, ck_hifi2, transpose_b=True, rot=True)),
    ("bmm_res out (tb=1) bfp8->bf16 LoFi  rot=T", lambda: BR.matmul(a_b8, b_b8, ck_lofi,  transpose_b=True, rot=True)),
    ("bmm_res out (tb=1) bfp8->bfp8 HiFi2 rot=T", lambda: BR.matmul(a_b8, b_b8, ck_hifi2, transpose_b=True, rot=True, out_dtype=ttnn.bfloat8_b)),
    ("bmm_res out (tb=1) bfp8->bfp8 LoFi  rot=T", lambda: BR.matmul(a_b8, b_b8, ck_lofi,  transpose_b=True, rot=True, out_dtype=ttnn.bfloat8_b)),
    ("bmm_res out (tb=1) bf16->bfp8 HiFi2 rot=T", lambda: BR.matmul(a_bf, b_bf, ck_hifi2, transpose_b=True, rot=True, out_dtype=ttnn.bfloat8_b)),
    ("bmm_res in  (ta=1) bf16->bf16 HiFi4 rot=T", lambda: BR.matmul(a_bf, b_bf, ck_hifi4, transpose_a=True, rot=True)),
    ("bmm_res in  (ta=1) bf16->bf16 HiFi2 rot=T", lambda: BR.matmul(a_bf, b_bf, ck_hifi2, transpose_a=True, rot=True)),
    ("bmm_res in  (ta=1) bf16->bf16 LoFi  rot=T", lambda: BR.matmul(a_bf, b_bf, ck_lofi,  transpose_a=True, rot=True)),
    ("bmm_res in  (ta=1) bfp8->bf16 HiFi2 rot=T", lambda: BR.matmul(a_b8, b_b8, ck_hifi2, transpose_a=True, rot=True)),
    ("bmm_res in  (ta=1) bfp8->bfp8 HiFi2 rot=T", lambda: BR.matmul(a_b8, b_b8, ck_hifi2, transpose_a=True, rot=True, out_dtype=ttnn.bfloat8_b)),
    ("bmm_res in  (ta=1) bfp8->bfp8 LoFi  rot=T", lambda: BR.matmul(a_b8, b_b8, ck_lofi,  transpose_a=True, rot=True, out_dtype=ttnn.bfloat8_b)),
    ("bmm_res out (tb=1) bf16->bf16 HiFi2 res_a", lambda: BR.matmul(a_bf, b_bf, ck_hifi2, transpose_b=True, rot=True, res_a=True)),
    ("bmm_res out (tb=1) bfp8->bfp8 HiFi2 res_a", lambda: BR.matmul(a_b8, b_b8, ck_hifi2, transpose_b=True, rot=True, out_dtype=ttnn.bfloat8_b, res_a=True)),
]:
    try:
        dt, clk, out = bench(tag, fn, iters=80)
        if out is None:
            print("    -> DECLINED", flush=True)
        else:
            if "(tb=1)" in tag:
                oh = ttnn.to_torch(out)
                print(f"    -> dtype={out.dtype} eq={torch.equal(oh, ref_br_h)} rel_rms={rel_rms(oh, ref_br_h):.5f}", flush=True)
            dealloc(out)
    except Exception as e:
        print(f"  {tag:46s} ERROR: {e}", flush=True)

dealloc((a_bf, b_bf, a_b8, b_b8))

# =========================================================================
# 3. T2cm (fused_tail_ln_cm, key=(8,8), S=512)
# =========================================================================
print("\n=== 3. T2cm (fused_tail_ln_cm, key=(8,8), S=512) ===", flush=True)
xcm_bf = to_tt(ref_br_h, ttnn.bfloat16)
xcm_b8 = to_tt(ref_br_h, ttnn.bfloat8_b)
g_b8 = to_tt(ref_g, ttnn.bfloat8_b)
g_bf = to_tt(ref_g, ttnn.bfloat16)
ln2_w = to_tt(torch.ones(1, C))
ln2_b = to_tt(torch.zeros(1, C))
wp2 = to_tt(torch.randn(C, C) * 0.05)
z_init_h = torch.randn(1, S, S, C) * 0.5
z_d = to_tt(z_init_h)

def run_t2(xcm=xcm_bf, g=g_b8, ck=ck_hifi4, rot=True):
    with T.lever_scope("trimul_t2,trimul_t2cm,trimul_t1g8"):
        TT.fused_tail_ln_cm(xcm, ln2_w, ln2_b, wp2, g, z_d, _ck4(ck), grid, eps=1e-5, rot=rot)
        return None

def bench_t2(tag, xcm=xcm_bf, g=g_b8, ck=ck_hifi4, rot=True, patch=None):
    saved = {k: getattr(TT, k) for k in (patch or {})}
    try:
        for k, v in (patch or {}).items(): setattr(TT, k, v)
        z_chk = to_tt(z_init_h)
        with T.lever_scope("trimul_t2,trimul_t2cm,trimul_t1g8"):
            chk_out = TT.fused_tail_ln_cm(xcm, ln2_w, ln2_b, wp2, g, z_chk, _ck4(ck), grid, eps=1e-5, rot=rot)
        if chk_out is None:
            print(f"  {tag:46s} DECLINED", flush=True)
            dealloc(z_chk)
            return None
        ttnn.synchronize_device(dev)
        chk_h = ttnn.to_torch(chk_out)
        dealloc(z_chk)
        dt, clk, _ = bench(tag, lambda: run_t2(xcm=xcm, g=g, ck=ck, rot=rot), iters=80)
        return chk_h
    except Exception as e:
        print(f"  {tag:46s} ERROR: {e}", flush=True)
        return None
    finally:
        for k, v in saved.items(): setattr(TT, k, v)

ref_t2_h = bench_t2("T2cm base (bf16 xcm, bfp8 g, HiFi4)")
for tag, kw in [
    ("T2cm bf16 g (normal mode)", dict(g=g_bf)),
    ("T2cm +MCAST (8,8)", dict(patch={"T2_MCAST": TT.T2_MCAST | {(8, 8)}})),
    ("T2cm +ZW (writer reads z)", dict(patch={"T2_ZW": True})),
    ("T2cm +MCAST+ZW", dict(patch={"T2_MCAST": TT.T2_MCAST | {(8, 8)}, "T2_ZW": True})),
    ("T2cm +T2_HIFI2", dict(patch={"T2_HIFI2": True})),
    ("T2cm +T2_PSIG=2", dict(patch={"T2_PSIG": 2})),
    ("T2cm +T2_LN_BATCH=True", dict(patch={"T2_LN_BATCH": True})),
    ("T2cm +T2_XPACE=2,GPACE=2", dict(patch={"T2_XPACE": 2, "T2_GPACE": 2})),
    ("T2cm +T2_XPACE=4,GPACE=2", dict(patch={"T2_XPACE": 4, "T2_GPACE": 2})),
    ("T2cm +T2CM_MIN_P=1", dict(patch={"T2CM_MIN_P": 1})),
    ("T2cm +T2CM_MIN_P=2", dict(patch={"T2CM_MIN_P": 2})),
    ("T2cm +T2CM_MIN_P=4", dict(patch={"T2CM_MIN_P": 4})),
    ("T2cm bfp8 xcm + bfp8 g (HiFi4)", dict(xcm=xcm_b8)),
    ("T2cm bfp8 xcm + bfp8 g + HIFI2 + MCAST", dict(xcm=xcm_b8, patch={"T2_HIFI2": True, "T2_MCAST": TT.T2_MCAST | {(8, 8)}})),
    ("T2cm bfp8 xcm + bfp8 g + HIFI2 + MCAST + ZW", dict(xcm=xcm_b8, patch={"T2_HIFI2": True, "T2_MCAST": TT.T2_MCAST | {(8, 8)}, "T2_ZW": True})),
    ("T2cm ck=LoFi", dict(ck=ck_lofi)),
    ("T2cm bfp8 xcm + ck=LoFi + MCAST + ZW", dict(xcm=xcm_b8, ck=ck_lofi, patch={"T2_MCAST": TT.T2_MCAST | {(8, 8)}, "T2_ZW": True})),
]:
    h = bench_t2(tag, **kw)
    if h is not None and ref_t2_h is not None:
        print(f"    -> eq={torch.equal(h, ref_t2_h)} rel_rms={rel_rms(h, ref_t2_h):.5f}", flush=True)

dealloc((xcm_bf, xcm_b8, g_b8, g_bf, ln2_w, ln2_b, wp2, z_d))

# =========================================================================
# 4. pair_swiglu_ws (C=256, H=1024, S=512, bfp8 weights, ws_ln_resid)
# =========================================================================
print("\n=== 4. pair_swiglu_ws (C=256, H=1024, S=512) ===", flush=True)
z_ws = to_tt(z_init_h)
w1_h = torch.randn(C, H_FF) * 0.05
w2_h = torch.randn(C, H_FF) * 0.05
w3_h = torch.randn(H_FF, C) * 0.05
ws_w = WS.weights(w1_h, w2_h, w3_h, dev, ttnn.bfloat8_b)
print(f"  ws chunks: {len(ws_w)}", flush=True)
lnw_ws = to_tt(torch.ones(1, C))
lnb_ws = to_tt(torch.zeros(1, C))

def run_ws(fid, silu_poly=None, pack_silu=False):
    w12, w3 = ws_w[0]
    WS.pair_swiglu(z_ws, w12, w3, fidelity=fid, silu_poly=silu_poly,
                   ln=(lnw_ws, lnb_ws, 1e-5), resid=z_ws, pack_silu=pack_silu)
    return None

for tag, kw in [
    ("WS normal (HiFi4, poly=2)", dict(fid=ttnn.MathFidelity.HiFi4, silu_poly=2)),
    ("WS normal (HiFi2, poly=2)", dict(fid=ttnn.MathFidelity.HiFi2, silu_poly=2)),
    ("WS fast   (LoFi,  poly=2)", dict(fid=ttnn.MathFidelity.LoFi,  silu_poly=2)),
    ("WS fast   (LoFi,  lut2=3)", dict(fid=ttnn.MathFidelity.LoFi,  silu_poly=3)),
    ("WS fast   (LoFi,  poly=2, pack_silu)", dict(fid=ttnn.MathFidelity.LoFi, silu_poly=2, pack_silu=True)),
    ("WS fast   (LoFi,  lut2=3, pack_silu)", dict(fid=ttnn.MathFidelity.LoFi, silu_poly=3, pack_silu=True)),
]:
    try:
        bench(tag, lambda kw=kw: run_ws(**kw), iters=80)
    except Exception as e:
        print(f"  {tag:46s} ERROR: {e}", flush=True)

print("\nDONE", flush=True)
