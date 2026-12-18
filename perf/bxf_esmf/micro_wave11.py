#!/usr/bin/env python3
"""Wave 11 synced micro-benchmark for ESMFold2 c_z=256 S=512 (628 trimul calls, 314 swiglu calls).

Measures exact device-synced ms/call, in-loop AICLK, bit-equality vs base, and rel_rms vs float64 for:
  1. T1 (fused_in_ln): LN_BLK/LN_FAST vs T1_LN_FUSED=1/2/3, HiFi2/LoFi, and T1+bmm_res DRAM vs a_fit res_a.
  2. T2 (T2CM vs T2PK): T2_WOVERLAP/RD_GZ/STAGE_DBL/LOFI vs T2PK (Mb=2/4, T2_LN_FUSED=0/1/3, HiFi2/LoFi).
  3. Pair SwiGLU: WS_LN_BLK/WS_LN_FAST/WS_ACT8.
"""
from __future__ import annotations
import argparse, json, os, statistics, sys, time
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

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=30)
args = ap.parse_args()

dev = T.get_device()
grid = tuple(T.COMPUTE_GRID_MAIN)
S, C, H_FF = 512, 256, 1024
print(f"host={os.uname().nodename} grid={grid} ncores={grid[0]*grid[1]} arch={T.arch_name()} l1={T._l1_bank_bytes()}", flush=True)


def rel_rms(a: torch.Tensor, ref64: torch.Tensor) -> float:
    d = a.to(torch.float64) - ref64
    return float(d.pow(2).mean().sqrt() / (ref64.pow(2).mean().sqrt() + 1e-12))


def dealloc(x):
    if isinstance(x, tuple):
        for t in x:
            if isinstance(t, ttnn.Tensor):
                ttnn.deallocate(t)
    elif isinstance(x, ttnn.Tensor):
        ttnn.deallocate(x)


def to_tt(x, dtype=ttnn.bfloat16):
    return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


def _ck(f):
    return ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)


def _ck4(c):
    return (c.math_fidelity, bool(c.math_approx_mode), bool(c.fp32_dest_acc_en), bool(c.dst_full_sync_en))


ck_hifi4 = _ck(ttnn.MathFidelity.HiFi4)
ck_hifi3 = _ck(ttnn.MathFidelity.HiFi3)
ck_hifi2 = _ck(ttnn.MathFidelity.HiFi2)
ck_lofi = _ck(ttnn.MathFidelity.LoFi)

results = []


def bench(section, name, fn, check_fn=None, iters=args.iters, warm=3, calls_per_fold=628):
    try:
        for _ in range(warm):
            out = fn()
            if out is None:
                raise RuntimeError("declined (returned None)")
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
        s0 = next(iter(sclk.values())) if sclk else {}
        aiclk = s0.get("median")
        extra = check_fn(res) if check_fn else {}
        dealloc(res)
        rec = {
            "section": section, "name": name, "ms": round(dt, 4),
            "fold_s": round(dt * calls_per_fold / 1000.0, 4),
            "aiclk_med": aiclk, "aiclk_min": s0.get("min"), **extra,
        }
        results.append(rec)
        ex_s = " ".join(f"{k}={v}" for k, v in extra.items())
        fs = rec["fold_s"]; print(f"  [{section:6s}] {name:34s} {dt:7.3f} ms ({fs:5.3f} s/{calls_per_fold}) clk={aiclk} {ex_s}", flush=True)
        return rec
    except Exception as e:
        rec = {"section": section, "name": name, "error": f"{type(e).__name__}: {e}"}
        results.append(rec)
        print(f"  [{section:6s}] {name:34s} ERROR: {e}", flush=True)
        return rec


# =========================================================================
# 1. T1 (fused_in_ln, key=(8,16,8), S=512, il=16, b8=True, b8_il16=True, g8=True)
# =========================================================================
print("\n=== 1. T1 (628 calls/fold) ===", flush=True)
x_h = torch.randn(1, S, S, C) * 0.5
ln_w_h = torch.ones(1, C) + torch.randn(1, C) * 0.05
ln_b_h = torch.randn(1, C) * 0.05
g_in_t = torch.randn(C, 2 * C) * 0.05
p_in_t = torch.randn(C, 2 * C) * 0.05
g_out_t = torch.randn(C, C) * 0.05
mask_h = torch.ones(1, S, S)

# float64 reference for T1
xf = x_h.double()
mu = xf.mean(-1, keepdim=True)
var = (xf - mu).pow(2).mean(-1, keepdim=True)
xn64 = (xf - mu) * torch.rsqrt(var + 1e-5) * ln_w_h.double() + ln_b_h.double()
ab64 = (xn64 @ p_in_t.double()) * torch.sigmoid(xn64 @ g_in_t.double())
a64 = ab64[..., :C].permute(0, 3, 1, 2).contiguous()
gout64 = xn64 @ g_out_t.double()

x_d = to_tt(x_h)
ln_w_d = to_tt(ln_w_h)
ln_b_d = to_tt(ln_b_h)
mask_d = to_tt(mask_h)
wpT_h, wgT_h, wgo_h = TT.t1_host_weights(g_in_t, p_in_t, g_out_t)
wpT_b8, wgT_b8, wgo_b8 = (to_tt(t, ttnn.bfloat8_b) for t in (wpT_h, wgT_h, wgo_h))

T1_KNOBS = ("T1_LN_BLK", "T1_LN_FAST", "T1_LN_FUSED", "T1_LN_TMP1", "T1_HIFI2", "T1_LOFI", "T1_RB", "T1_L1_OUTPUT", "T1_LN_BATCH")
T1_DEF = {k: getattr(TT, k) for k in T1_KNOBS}


def reset_t1():
    for k, v in T1_DEF.items():
        setattr(TT, k, v)


t1_base_a = None
t1_base_g = None


def t1_check(res):
    global t1_base_a, t1_base_g
    a_t, b_t, g_t = res
    ah = ttnn.to_torch(a_t).float()
    gh = ttnn.to_torch(g_t).float()
    if t1_base_a is None:
        t1_base_a, t1_base_g = ah.clone(), gh.clone()
    return {
        "eq": bool(torch.equal(ah, t1_base_a) and torch.equal(gh, t1_base_g)),
        "rms_a": round(rel_rms(ah, a64), 5),
        "rms_g": round(rel_rms(gh, gout64), 5),
    }


T1_LEV_BASE = "trimul_t1,trimul_t1_c256,trimul_t1w8,trimul_t1_psig,trimul_t1g8,trimul_t1b8,trimul_t1b8_il16,trimul_sig_lut2"


def make_t1(overrides, levers=T1_LEV_BASE, ck=ck_hifi3):
    def _run():
        reset_t1()
        for k, v in overrides.items():
            setattr(TT, k, v)
        with T.lever_scope(levers):
            return TT.fused_in_ln(x_d, ln_w_d, ln_b_d, wpT_b8, wgT_b8, wgo_b8, _ck4(ck), grid,
                                  mask=mask_d, eps=1e-5, b8=True, g8=True, fg=False, sp=True, b8_il16=True)
    return _run


bench("t1", "base_main", make_t1({}), t1_check)
bench("t1", "lnblk4_fast", make_t1({"T1_LN_BLK": 4, "T1_LN_FAST": True}), t1_check)
bench("t1", "ln_fused_1", make_t1({"T1_LN_FUSED": 1}), t1_check)
bench("t1", "ln_fused_2", make_t1({"T1_LN_FUSED": 2}), t1_check)
bench("t1", "ln_fused_3", make_t1({"T1_LN_FUSED": 3}), t1_check)
bench("t1", "ln_fused_3_blk4", make_t1({"T1_LN_FUSED": 3, "T1_LN_BLK": 4}), t1_check)
bench("t1", "ln_fused_3_hifi2", make_t1({"T1_LN_FUSED": 3, "T1_HIFI2": True}), t1_check)
bench("t1", "ln_fused_3_lofi", make_t1({"T1_LN_FUSED": 3, "T1_LOFI": True}), t1_check)
bench("t1", "lnblk4_fast_hifi2", make_t1({"T1_LN_BLK": 4, "T1_LN_FAST": True, "T1_HIFI2": True}), t1_check)
bench("t1", "lnblk4_fast_lofi", make_t1({"T1_LN_BLK": 4, "T1_LN_FAST": True, "T1_LOFI": True}), t1_check)
bench("t1", "rb1_afit_only", make_t1({"T1_LN_BLK": 4, "T1_LN_FAST": True, "T1_RB": 1, "T1_L1_OUTPUT": "a_fit"}), t1_check)

# T1 + bmm_res paired!
print("\n=== 1b. T1 + bmm_res pair (628 calls/fold) ===", flush=True)


def make_t1_bmm(overrides, tail_split=1, use_res_a=False, ta=False, tb=True):
    def _run():
        reset_t1()
        for k, v in overrides.items():
            setattr(TT, k, v)
        with T.lever_scope(T1_LEV_BASE + ",trimul_bres,trimul_bres_hifi2"):
            a_t, b_t, g_t = TT.fused_in_ln(x_d, ln_w_d, ln_b_d, wpT_b8, wgT_b8, wgo_b8, _ck4(ck_hifi3), grid,
                                           mask=mask_d, eps=1e-5, b8=True, g8=True, fg=False, sp=True, b8_il16=True)
            if use_res_a and a_t.memory_config() == ttnn.L1_MEMORY_CONFIG:
                out = BR.matmul(a_t, b_t, compute_kernel_config=ck_hifi2, transpose_a=ta, transpose_b=tb,
                                res_a=True, tail_split=2, tail_n_split=4,
                                a_pace=0 if ta else 4, ag_raw=2 if ta else None, b_pace=8 if ta else 0,
                                rot=True)
            else:
                out = BR.matmul(a_t, b_t, compute_kernel_config=ck_hifi2, transpose_a=ta, transpose_b=tb,
                                tail_split=tail_split, rot=True)
            ttnn.deallocate(a_t); ttnn.deallocate(b_t); ttnn.deallocate(g_t)
            return out
    return _run


bench("t1+bmm", "dram_ts1_out", make_t1_bmm({"T1_LN_BLK": 4, "T1_LN_FAST": True}, tail_split=1, use_res_a=False, ta=False, tb=True))
bench("t1+bmm", "dram_ts4_out", make_t1_bmm({"T1_LN_BLK": 4, "T1_LN_FAST": True}, tail_split=4, use_res_a=False, ta=False, tb=True))
bench("t1+bmm", "afit_resa_out", make_t1_bmm({"T1_LN_BLK": 4, "T1_LN_FAST": True, "T1_RB": 1, "T1_L1_OUTPUT": "a_fit"}, use_res_a=True, ta=False, tb=True))
bench("t1+bmm", "dram_ts1_in", make_t1_bmm({"T1_LN_BLK": 4, "T1_LN_FAST": True}, tail_split=1, use_res_a=False, ta=True, tb=False))
bench("t1+bmm", "afit_resa_in", make_t1_bmm({"T1_LN_BLK": 4, "T1_LN_FAST": True, "T1_RB": 1, "T1_L1_OUTPUT": "a_fit"}, use_res_a=True, ta=True, tb=False))
bench("t1+bmm", "lnf3_dram_ts1_out", make_t1_bmm({"T1_LN_FUSED": 3}, tail_split=1, use_res_a=False, ta=False, tb=True))
reset_t1()

# =========================================================================
# 2. T2 (T2CM vs T2PK, key=(8,8), S=512, 628 calls/fold)
# =========================================================================
print("\n=== 2. T2 (T2CM vs T2PK, 628 calls/fold) ===", flush=True)
xcm_h = torch.randn(1, C, S, S) * 0.5
x_moved_h = xcm_h.permute(0, 2, 3, 1).contiguous()
wp_h = torch.randn(C, C) * 0.05
g_h = torch.randn(1, S, S, C) * 0.5
z_h = torch.randn(1, S, S, C) * 0.5

# float64 reference for T2
xm64 = x_moved_h.double()
mu2 = xm64.mean(-1, keepdim=True)
var2 = (xm64 - mu2).pow(2).mean(-1, keepdim=True)
xln64 = (xm64 - mu2) * torch.rsqrt(var2 + 1e-5) * ln_w_h.double() + ln_b_h.double()
t2_ref64 = z_h.double() + (xln64 @ wp_h.double()) * torch.sigmoid(g_h.double())

xcm_d = to_tt(xcm_h)
x_dummy_d = to_tt(x_moved_h)
wp_d = to_tt(wp_h)
g_d = to_tt(g_h, ttnn.bfloat8_b)
z_orig_d = to_tt(z_h)

T2_KNOBS = ("T2_ROT_CM", "T2_LN_BLK", "T2_LN_FAST", "T2_LN_FUSED", "T2_LN_BATCH", "T2_HIFI2", "T2_LOFI",
            "T2_STAGE_DBL", "T2_WOVERLAP", "T2_RD_GZ", "T2PK", "T2PK_MB", "T2PK_IN", "T2_SBW")
T2_DEF = {k: getattr(TT, k) for k in T2_KNOBS}


def reset_t2():
    for k, v in T2_DEF.items():
        setattr(TT, k, v)


t2_base_out = None


def t2_check(res):
    global t2_base_out
    oh = ttnn.to_torch(res).float()
    if t2_base_out is None:
        t2_base_out = oh.clone()
    return {
        "eq": bool(torch.equal(oh, t2_base_out)),
        "rms": round(rel_rms(oh, t2_ref64), 5),
    }


def make_t2cm(overrides, levers="trimul_t2,trimul_t2cm,trimul_t2_psig,trimul_sig_lut2", ck=ck_hifi3):
    def _run():
        reset_t2()
        for k, v in overrides.items():
            setattr(TT, k, v)
        z_copy = ttnn.clone(z_orig_d, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        with T.lever_scope(levers):
            out = TT.fused_tail_ln_cm(xcm_d, ln_w_d, ln_b_d, wp_d, g_d, z_copy, _ck4(ck), grid, eps=1e-5, rot=False)
        if out is None:
            ttnn.deallocate(z_copy)
        return out
    return _run


def make_t2pk(overrides, levers="trimul_t2,trimul_t2pk,trimul_t2_psig,trimul_sig_lut2,trimul_ln_fused", ck=ck_hifi3):
    def _run():
        reset_t2()
        for k, v in overrides.items():
            setattr(TT, k, v)
        z_copy = ttnn.clone(z_orig_d, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        with T.lever_scope(levers):
            out = TT.fused_tail_ln(x_dummy_d, ln_w_d, ln_b_d, wp_d, g_d, z_copy, _ck4(ck), grid, eps=1e-5, xcm=xcm_d)
        if out is None:
            ttnn.deallocate(z_copy)
        return out
    return _run


# Measure clone overhead once so we know exact net T2 time
clone_rec = bench("t2_aux", "z_clone_overhead", lambda: ttnn.clone(z_orig_d, memory_config=ttnn.DRAM_MEMORY_CONFIG), calls_per_fold=628)

bench("t2cm", "base_psig_lut2", make_t2cm({}), t2_check)
bench("t2cm", "lnblk4_fast_hifi2", make_t2cm({"T2_LN_BLK": 4, "T2_LN_FAST": True, "T2_HIFI2": True}), t2_check)
bench("t2cm", "wov0_sdbl", make_t2cm({"T2_LN_BLK": 4, "T2_LN_FAST": True, "T2_HIFI2": True, "T2_STAGE_DBL": True, "T2_WOVERLAP": True, "T2_RD_GZ": 0}), t2_check)
bench("t2cm", "wov3_sdbl", make_t2cm({"T2_LN_BLK": 4, "T2_LN_FAST": True, "T2_HIFI2": True, "T2_STAGE_DBL": True, "T2_WOVERLAP": True, "T2_RD_GZ": 3}), t2_check)
bench("t2cm", "wov0_lofi", make_t2cm({"T2_LN_BLK": 4, "T2_LN_FAST": True, "T2_LOFI": True, "T2_STAGE_DBL": True, "T2_WOVERLAP": True, "T2_RD_GZ": 0}), t2_check)

bench("t2pk", "mb2_in2_f0_hifi2", make_t2pk({"T2PK_MB": 2, "T2PK_IN": 2, "T2_LN_FUSED": 0, "T2_HIFI2": True}), t2_check)
bench("t2pk", "mb2_in2_f1_hifi2", make_t2pk({"T2PK_MB": 2, "T2PK_IN": 2, "T2_LN_FUSED": 1, "T2_HIFI2": True}), t2_check)
bench("t2pk", "mb2_in2_f3_hifi2", make_t2pk({"T2PK_MB": 2, "T2PK_IN": 2, "T2_LN_FUSED": 3, "T2_HIFI2": True}), t2_check)
bench("t2pk", "mb2_in1_f3_hifi2", make_t2pk({"T2PK_MB": 2, "T2PK_IN": 1, "T2_LN_FUSED": 3, "T2_HIFI2": True}), t2_check)
bench("t2pk", "mb4_in2_f3_hifi2", make_t2pk({"T2PK_MB": 4, "T2PK_IN": 2, "T2_LN_FUSED": 3, "T2_HIFI2": True}), t2_check)
bench("t2pk", "mb2_in2_f3_lofi", make_t2pk({"T2PK_MB": 2, "T2PK_IN": 2, "T2_LN_FUSED": 3, "T2_LOFI": True}), t2_check)

# T2PK with bfp8 xcm (trimul_x8 + pair_x8t): halves xcm DRAM (128->64 MB) + halves L1 cb_x (512->256 KB)!
xcm_b8_d = to_tt(xcm_h, ttnn.bfloat8_b)
x_dummy_b8_d = to_tt(x_moved_h, ttnn.bfloat8_b)

def make_t2pk_b8(overrides, levers="trimul_t2,trimul_t2pk,trimul_x8,pair_x8t,trimul_t2_psig,trimul_sig_lut2,trimul_ln_fused", ck=ck_hifi3):
    def _run():
        reset_t2()
        for k, v in overrides.items():
            setattr(TT, k, v)
        z_copy = ttnn.clone(z_orig_d, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        with T.lever_scope(levers):
            out = TT.fused_tail_ln(x_dummy_b8_d, ln_w_d, ln_b_d, wp_d, g_d, z_copy, _ck4(ck), grid, eps=1e-5, xcm=xcm_b8_d)
        if out is None:
            ttnn.deallocate(z_copy)
        return out
    return _run

bench("t2pk8", "b8_mb2_in2_f3_hifi2", make_t2pk_b8({"T2PK_MB": 2, "T2PK_IN": 2, "T2_LN_FUSED": 3, "T2_HIFI2": True}), t2_check)
bench("t2pk8", "b8_mb4_in2_f3_hifi2", make_t2pk_b8({"T2PK_MB": 4, "T2PK_IN": 2, "T2_LN_FUSED": 3, "T2_HIFI2": True}), t2_check)
bench("t2pk8", "b8_mb4_in2_f3_lofi", make_t2pk_b8({"T2PK_MB": 4, "T2PK_IN": 2, "T2_LN_FUSED": 3, "T2_LOFI": True}), t2_check)
bench("t2pk8", "b8_mb2_in1_f3_hifi2", make_t2pk_b8({"T2PK_MB": 2, "T2PK_IN": 1, "T2_LN_FUSED": 3, "T2_HIFI2": True}), t2_check)

# Also price bmm_res bf16 vs bfp8 output!
a_b8_d = to_tt(xcm_h, ttnn.bfloat8_b)
b_b8_d = to_tt(xcm_h, ttnn.bfloat8_b)
bench("bmm", "dram_bf16_out_ts1", lambda: BR.matmul(a_b8_d, b_b8_d, compute_kernel_config=ck_hifi2, transpose_a=False, transpose_b=True, tail_split=1, rot=True, out_dtype=ttnn.bfloat16))
bench("bmm", "dram_bfp8_out_ts1", lambda: BR.matmul(a_b8_d, b_b8_d, compute_kernel_config=ck_hifi2, transpose_a=False, transpose_b=True, tail_split=1, rot=False, out_dtype=ttnn.bfloat8_b))
bench("bmm", "dram_bfp8_out_ts4", lambda: BR.matmul(a_b8_d, b_b8_d, compute_kernel_config=ck_hifi2, transpose_a=False, transpose_b=True, tail_split=4, rot=False, out_dtype=ttnn.bfloat8_b))
bench("bmm", "dram_bfp8_out_lofi", lambda: BR.matmul(a_b8_d, b_b8_d, compute_kernel_config=ck_lofi, transpose_a=False, transpose_b=True, tail_split=1, rot=False, out_dtype=ttnn.bfloat8_b))
reset_t2()

# =========================================================================
# 3. Pair SwiGLU (314 calls/fold)
# =========================================================================
print("\n=== 3. Pair SwiGLU (314 calls/fold) ===", flush=True)
w12_h = torch.randn(C, 2 * H_FF) * 0.05
w3_h = torch.randn(H_FF, C) * 0.05
w12_d = to_tt(w12_h, ttnn.bfloat8_b)
w3_d = to_tt(w3_h, ttnn.bfloat8_b)

WS_DEF = {"WS_LN_BLK": WS.WS_LN_BLK, "WS_LN_FAST": WS.WS_LN_FAST, "WS_ACT8": WS.WS_ACT8}


def make_ws(overrides):
    def _run():
        for k, v in WS_DEF.items():
            setattr(WS, k, v)
        for k, v in overrides.items():
            setattr(WS, k, v)
        z_copy = ttnn.clone(z_orig_d, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        with T.lever_scope("transition_ws,ws_resid,ws_lofi,ws_ln_resid,ws_lut2,ws_psilu"):
            out = WS.pair_swiglu(z_copy, w12_d, w3_d, fidelity=ttnn.MathFidelity.LoFi,
                                 silu_poly=2, ln=(ln_w_d, ln_b_d, 1e-5), resid=z_copy)
        return out
    return _run


bench("ws", "base_main", make_ws({}), calls_per_fold=314)
bench("ws", "lnblk4_fast", make_ws({"WS_LN_BLK": 4, "WS_LN_FAST": True}), calls_per_fold=314)
bench("ws", "lnblk4_fast_act8", make_ws({"WS_LN_BLK": 4, "WS_LN_FAST": True, "WS_ACT8": True}), calls_per_fold=314)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps({"grid": grid, "results": results}, indent=2) + "\n")
print(f"\nWrote {args.out}", flush=True)
