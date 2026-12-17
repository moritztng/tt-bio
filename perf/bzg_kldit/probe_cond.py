#!/usr/bin/env python3
"""Op probe for Token DiT Conditioning block (15.1 ms/step) + AdaLN (5.75 ms/step) at B=8, S=512."""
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
g = dev.compute_with_storage_grid_size()
grid = (int(g.x), int(g.y))
print(f"device grid={grid} visible={os.environ.get('TT_VISIBLE_DEVICES')}", flush=True)

B, S, D = 8, 512, 768
W_WIDE = 48 * D   # 36864
W_LAY = 2 * D     # 1536
ckc_h4 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
sig_act = T.mm_sigmoid(ckc_h4)

def to_tt(x, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench(name, fn, ref_t=None, slice_ref=None, warmup=3, rounds=10, reps=4):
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
    print(f"{name:44s} med={med:.4f} ms (min={min(times):.4f}) eq={eq} max_abs={max_abs} {clk.line()}", flush=True)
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
w_lay3 = to_tt(w_wide_h[:, :3 * D].contiguous())
b_lay3 = to_tt(b_wide_h[:3 * D].contiguous())

print("\n=== PART 1: WIDE COND SIGMOID (768->36864, 2 calls/step) vs PER-LAYER (768->1536, x24) ===", flush=True)
_, ref_sig = bench("wide_sig_base_nogrid",
                   lambda: ttnn.linear(s_dram, w_wide, bias=b_wide, compute_kernel_config=ckc_h4, activation=sig_act),
                   reps=3)
bench("wide_sig_core_grid_main",
      lambda: ttnn.linear(s_dram, w_wide, bias=b_wide, compute_kernel_config=ckc_h4, activation=sig_act, core_grid=T.CORE_GRID_MAIN),
      ref_t=ref_sig, reps=3)

# Test per-layer 768->1536 (multiply time by 24 to compare to 1 wide call!)
for name, fn in [
    ("lay1536_sig_nogrid_dram",       lambda: ttnn.linear(s_dram, w_lay, bias=b_lay, compute_kernel_config=ckc_h4, activation=sig_act)),
    ("lay1536_sig_grid_dram",         lambda: ttnn.linear(s_dram, w_lay, bias=b_lay, compute_kernel_config=ckc_h4, activation=sig_act, core_grid=T.CORE_GRID_MAIN)),
    ("lay1536_sig_grid_l1",           lambda: ttnn.linear(s_dram, w_lay, bias=b_lay, compute_kernel_config=ckc_h4, activation=sig_act, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)),
    ("lay1536_sig_grid_sl1_outl1",    lambda: ttnn.linear(s_l1,   w_lay, bias=b_lay, compute_kernel_config=ckc_h4, activation=sig_act, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)),
    ("lay1536_plain_then_sig_l1",     lambda: ttnn.sigmoid_(ttnn.linear(s_l1, w_lay, bias=b_lay, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG))),
    ("lay1536_nogrid_plain_sig_l1",   lambda: ttnn.sigmoid_(ttnn.linear(s_l1, w_lay, bias=b_lay, compute_kernel_config=ckc_h4, memory_config=ttnn.L1_MEMORY_CONFIG))),
]:
    try:
        m, _ = bench(name, fn, ref_t=ref_sig, slice_ref=W_LAY, reps=8)
        print(f"    -> x24 layers = {m * 24:.3f} ms/call (x48 = {m * 48:.3f} ms/step)", flush=True)
    except Exception as e:
        print(f"{name:44s} FAILED: {e}", flush=True)

# Sweep explicit 2D ProgramConfig on lay1536_sig to find exact matching in0_block_w AND fastest!
print("\n=== PART 1b: EXPLICIT 2D CONFIG SWEEP ON lay1536_sig (L1 out, s in L1) ===", flush=True)
for kb in (1, 2, 3, 4, 6, 8, 12, 24):
    for mb, nb, sh, sw in ((13, 4, 1, 4), (13, 4, 1, 2), (16, 4, 2, 2), (13, 4, 2, 2), (8, 4, 2, 2)):
        if mb % sh or nb % sw or 24 % kb:
            continue
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
            in0_block_w=kb, out_subblock_h=sh, out_subblock_w=sw,
            per_core_M=mb, per_core_N=nb, transpose_mcast=False,
            fused_activation=(ttnn.UnaryOpType.SIGMOID, []),
        )
        nm = f"cfg_kb{kb}_m{mb}_n{nb}_s{sh}x{sw}_sig_l1"
        try:
            m, _ = bench(nm, lambda cfg=cfg: ttnn.linear(s_l1, w_lay, bias=b_lay, compute_kernel_config=ckc_h4,
                                                         program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
                         ref_t=ref_sig, slice_ref=W_LAY, reps=8)
            print(f"    -> x24 = {m*24:.3f} ms", flush=True)
        except Exception as e:
            pass

print("\n=== PART 2: WIDE COND PLAIN SHIFT (768->36864, 1 call/step) vs PER-LAYER (768->1536, x24) ===", flush=True)
_, ref_pl = bench("wide_plain_base_nogrid",
                  lambda: ttnn.linear(s_dram, w_wide, compute_kernel_config=ckc_h4), reps=3)
for name, fn in [
    ("lay1536_plain_nogrid_l1",       lambda: ttnn.linear(s_l1, w_lay, compute_kernel_config=ckc_h4, memory_config=ttnn.L1_MEMORY_CONFIG)),
    ("lay1536_plain_grid_l1",         lambda: ttnn.linear(s_l1, w_lay, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)),
]:
    m, _ = bench(name, fn, ref_t=ref_pl, slice_ref=W_LAY, reps=8)
    print(f"    -> x24 layers = {m * 24:.3f} ms/step", flush=True)

# Also test minimal_matmul on wide_plain AND lay1536_plain!
for m_b, k_b, n_b, sh, sw in ((8, 4, 8, 2, 2), (8, 8, 8, 2, 2), (8, 4, 4, 2, 2), (8, 8, 4, 2, 2), (16, 4, 4, 2, 2)):
    cfg = ttnn.MinimalMatmulConfig(M_block_size=m_b, K_block_size=k_b, N_block_size=n_b, subblock_h=sh, subblock_w=sw,
                                   compute_with_storage_grid_size=ttnn.CoreCoord(12, 10))
    try:
        m, _ = bench(f"minmm_wide_m{m_b}k{k_b}n{n_b}",
                     lambda cfg=cfg: ttnn.experimental.minimal_matmul(s_dram, w_wide, compute_kernel_config=ckc_h4, config=cfg),
                     ref_t=ref_pl, reps=3)
    except Exception as e:
        print(f"minmm_wide_m{m_b}k{k_b}n{n_b} FAILED: {e}", flush=True)
    try:
        m, _ = bench(f"minmm_lay1536_m{m_b}k{k_b}n{n_b}_l1",
                     lambda cfg=cfg: ttnn.experimental.minimal_matmul(s_l1, w_lay, compute_kernel_config=ckc_h4, config=cfg,
                                                                      memory_config=ttnn.L1_MEMORY_CONFIG),
                     ref_t=ref_pl, slice_ref=W_LAY, reps=8)
        print(f"    -> x24 = {m*24:.3f} ms/step", flush=True)
    except Exception as e:
        pass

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

_, ref_ad = bench("adaln_base_dram_wide36864", adaln_base, reps=8)
bench("adaln_lnl1_dram_wide36864", adaln_lnl1_dramwide, ref_t=ref_ad, reps=8)
bench("adaln_lnl1_l1_cond1536", adaln_lnl1_l1cond, ref_t=ref_ad, reps=8)
