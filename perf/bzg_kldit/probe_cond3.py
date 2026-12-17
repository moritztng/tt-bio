#!/usr/bin/env python3
"""Fast targeted probe on chip 20: bit-exact sigmoid match for lay1536_kb2 + AdaLN L1 speed."""
import os, sys, time, statistics
from pathlib import Path
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
from clocksample import during
import tt_bio.tenstorrent as T
from tt_bio import addcmul_at as AT

torch.manual_seed(0)
dev = T.get_device()
B, S, D = 8, 512, 768
W_WIDE = 48 * D
W_LAY = 2 * D
ckc_h4 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
sig_act = T.mm_sigmoid(ckc_h4)

def to_tt(x, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench(name, fn, ref_t=None, slice_ref=None, warmup=3, rounds=10, reps=8):
    out = fn()
    ttnn.synchronize_device(dev)
    res_t = ttnn.to_torch(out).float()
    eq = None
    max_abs = None
    if ref_t is not None:
        r = ref_t if slice_ref is None else ref_t[..., :slice_ref]
        eq = bool(torch.equal(res_t, r))
        max_abs = float((res_t - r).abs().max().item())
    ttnn.deallocate(out)
    for _ in range(warmup):
        o = fn()
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    times = []
    with during(period=0.05) as clk:
        for _ in range(rounds):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                o = fn()
                ttnn.deallocate(o)
            ttnn.synchronize_device(dev)
            times.append((time.perf_counter() - t0) * 1e3 / reps)
    med = statistics.median(times)
    print(f"{name:46s} med={med:.4f} ms (min={min(times):.4f}) eq={eq} max_abs={max_abs} {clk.line()}", flush=True)
    return med, res_t

s_h = torch.randn(B, S, D, dtype=torch.bfloat16) * 0.2
w_wide_h = torch.randn(D, W_WIDE, dtype=torch.bfloat16) * 0.05
b_wide_h = torch.randn(W_WIDE, dtype=torch.bfloat16) * 0.05
s_dram = to_tt(s_h)
s_l1 = to_tt(s_h, mc=ttnn.L1_MEMORY_CONFIG)
w_wide = to_tt(w_wide_h)
b_wide = to_tt(b_wide_h)
w_lay = to_tt(w_wide_h[:, :W_LAY].contiguous())
b_lay = to_tt(b_wide_h[:W_LAY].contiguous())

_, ref_sig = bench("wide_sig_base_nogrid",
                   lambda: ttnn.linear(s_dram, w_wide, bias=b_wide, compute_kernel_config=ckc_h4, activation=sig_act),
                   reps=3)

# Test UnaryWithParam modes and separate sigmoid!
for label, uwp in [
    ("uwp_default", ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)),
    ("uwp_4_0",     ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)),
    ("uwp_4_1",     ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 1.0)),
    ("uwp_4_2",     ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 2.0)),
]:
    cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=2, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
        fused_activation=uwp,
    )
    try:
        m, _ = bench(f"lay1536_kb2_{label}_l1",
                     lambda cfg=cfg: ttnn.linear(s_l1, w_lay, bias=b_lay, compute_kernel_config=ckc_h4,
                                                 program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
                     ref_t=ref_sig, slice_ref=W_LAY)
        print(f"    -> x24 = {m*24:.3f} ms (x48 = {m*48:.3f} ms/step)", flush=True)
    except Exception as e:
        print(f"{label} FAILED: {e}", flush=True)

# Check why lay1536_sig_nogrid_dram was eq=True: test lay1536_sig_nogrid_l1 AND kb2_plain + ttnn.sigmoid!
m, _ = bench("lay1536_sig_nogrid_l1",
             lambda: ttnn.linear(s_l1, w_lay, bias=b_lay, compute_kernel_config=ckc_h4, activation=sig_act,
                                 memory_config=ttnn.L1_MEMORY_CONFIG),
             ref_t=ref_sig, slice_ref=W_LAY)
print(f"    -> x24 = {m*24:.3f} ms (x48 = {m*48:.3f} ms/step)", flush=True)

# Check kb=2 plain + separate sigmoid (Accurate / FastApproximate / AccurateWithFastAndApprox)
cfg_plain_kb2 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
    compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
    in0_block_w=2, out_subblock_h=1, out_subblock_w=4,
    per_core_M=13, per_core_N=4, transpose_mcast=False,
)
for sm_name, sm in [
    ("Accurate", ttnn.unary.SigmoidMode.Accurate),
    ("FastApproximate", ttnn.unary.SigmoidMode.FastApproximate),
]:
    def run_sep(sm=sm):
        y = ttnn.linear(s_l1, w_lay, bias=b_lay, compute_kernel_config=ckc_h4,
                        program_config=cfg_plain_kb2, memory_config=ttnn.L1_MEMORY_CONFIG)
        z = ttnn.sigmoid(y, mode=sm, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(y)
        return z
    try:
        m, _ = bench(f"lay1536_kb2_plain_plus_sig_{sm_name}_l1", run_sep, ref_t=ref_sig, slice_ref=W_LAY)
        print(f"    -> x24 = {m*24:.3f} ms (x48 = {m*48:.3f} ms/step)", flush=True)
    except Exception as e:
        print(f"sep {sm_name} FAILED: {e}", flush=True)

# Check 1D program config with in0_block_w=2 and mcast_in0=True on 12x10!
for mcast_in0 in (True, False):
    for kb in (1, 2, 4, 8):
        try:
            cfg1d = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=kb, out_subblock_h=1, out_subblock_w=4,
                per_core_M=128 if not mcast_in0 else 2,
                per_core_N=1 if not mcast_in0 else 48,
                fuse_batch=True,
                fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID),
                mcast_in0=mcast_in0,
            )
            m, _ = bench(f"lay1536_1d_mi{int(mcast_in0)}_kb{kb}_l1",
                         lambda cfg1d=cfg1d: ttnn.linear(s_l1, w_lay, bias=b_lay, compute_kernel_config=ckc_h4,
                                                         program_config=cfg1d, memory_config=ttnn.L1_MEMORY_CONFIG),
                         ref_t=ref_sig, slice_ref=W_LAY)
            print(f"    -> x24 = {m*24:.3f} ms (x48 = {m*48:.3f} ms/step)", flush=True)
        except Exception as e:
            pass

# Also check PART 3 AdaLN!
print("\n=== PART 3: AdaLN (layer_norm + addcmul_at, 48 calls/step) ===", flush=True)
a_dram = to_tt(torch.randn(B, S, D, dtype=torch.bfloat16) * 0.2)
wide_sc = ttnn.linear(s_dram, w_wide, bias=b_wide, compute_kernel_config=ckc_h4, activation=sig_act)
wide_sh = ttnn.linear(s_dram, w_wide, compute_kernel_config=ckc_h4)
lay_sc_l1 = to_tt(ttnn.to_torch(wide_sc)[..., :W_LAY].contiguous(), mc=ttnn.L1_MEMORY_CONFIG)
lay_sh_l1 = to_tt(ttnn.to_torch(wide_sh)[..., :W_LAY].contiguous(), mc=ttnn.L1_MEMORY_CONFIG)
ttnn.synchronize_device(dev)

def adaln_base():
    an = ttnn.layer_norm(a_dram, epsilon=1e-5, compute_kernel_config=ckc_h4)
    out = AT.addcmul_at(wide_sh, an, wide_sc, D, x_off=0, z_off=0)
    ttnn.deallocate(an)
    return out

def adaln_lnl1_dramwide():
    an = ttnn.layer_norm(a_dram, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=ttnn.L1_MEMORY_CONFIG)
    out = AT.addcmul_at(wide_sh, an, wide_sc, D, x_off=0, z_off=0)
    ttnn.deallocate(an)
    return out

def adaln_lnl1_l1cond():
    an = ttnn.layer_norm(a_dram, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=ttnn.L1_MEMORY_CONFIG)
    out = AT.addcmul_at(lay_sh_l1, an, lay_sc_l1, D, x_off=0, z_off=0)
    ttnn.deallocate(an)
    return out

_, ref_ad = bench("adaln_base_dram_wide36864", adaln_base)
bench("adaln_lnl1_dram_wide36864", adaln_lnl1_dramwide, ref_t=ref_ad)
bench("adaln_lnl1_l1_cond1536", adaln_lnl1_l1cond, ref_t=ref_ad)
