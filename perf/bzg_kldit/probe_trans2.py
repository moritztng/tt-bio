#!/usr/bin/env python3
"""Round 2 probe for Token Transition (768->1536 x 3 + 2 mul) — 2D ProgramConfig & mm_gate & fused 4608."""
import os, sys, time, statistics
from pathlib import Path
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
from clocksample import during
import tt_bio.tenstorrent as T

torch.manual_seed(0)
dev = T.get_device()
g = dev.compute_with_storage_grid_size()
grid = (int(g.x), int(g.y))
print(f"device grid={grid} visible={os.environ.get('TT_VISIBLE_DEVICES')}", flush=True)

B, S, D = 8, 512, 768
ckc = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)

def to_tt(x, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench(name, fn, ref_t=None, warmup=4, rounds=12, reps=8):
    out = fn()
    ttnn.synchronize_device(dev)
    res_t = ttnn.to_torch(out).float()
    eq = None
    max_abs = None
    if ref_t is not None:
        eq = bool(torch.equal(res_t, ref_t))
        max_abs = float((res_t - ref_t).abs().max().item())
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

a_h = torch.randn(B, S, D, dtype=torch.bfloat16) * 0.2
w_sw_h = torch.randn(D, 1536, dtype=torch.bfloat16) * 0.05
w_gt_h = torch.randn(D, 1536, dtype=torch.bfloat16) * 0.05
w_ab_h = torch.randn(D, 1536, dtype=torch.bfloat16) * 0.05
a_dram = to_tt(a_h)
a_l1 = to_tt(a_h, mc=ttnn.L1_MEMORY_CONFIG)
w_sw = to_tt(w_sw_h)
w_gt = to_tt(w_gt_h)
w_ab = to_tt(w_ab_h)

print("\n=== PART 1: SINGLE TRANSITION LINEAR (768->1536 -> L1) ===", flush=True)
_, ref_lin = bench("lin1536_base_dram_in_l1_out",
                   lambda: ttnn.linear(a_dram, w_sw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG))
bench("lin1536_l1_in_l1_out",
      lambda: ttnn.linear(a_l1, w_sw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG),
      ref_t=ref_lin)

# Test fused SILU activation on gates linear!
_, ref_silu_sep = bench("gates_lin_then_silu_mul_ref",
                        lambda: (lambda g, s: (ttnn.multiply_(g, s, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]), ttnn.deallocate(s))[0])(
                            ttnn.linear(a_l1, w_gt, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG),
                            ttnn.linear(a_l1, w_sw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)))

for kb in (2, 3, 4, 6, 8, 12):
    for gx, gy, mb, nb, sh, sw in ((12, 10, 13, 4, 1, 4), (12, 8, 16, 4, 2, 2), (12, 8, 16, 4, 1, 4), (12, 8, 16, 4, 4, 1)):
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
            in0_block_w=kb, out_subblock_h=sh, out_subblock_w=sw,
            per_core_M=mb, per_core_N=nb, transpose_mcast=False,
        )
        try:
            bench(f"lin1536_kb{kb}_g{gx}x{gy}_s{sh}x{sw}_l1",
                  lambda cfg=cfg: ttnn.linear(a_l1, w_sw, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
                  ref_t=ref_lin)
        except Exception as e:
            pass

# Test fused SILU inside gates linear!
silu_ckc = T.silu_ckc(ckc)
def run_fused_silu():
    g = ttnn.linear(a_l1, w_gt, compute_kernel_config=silu_ckc, core_grid=T.CORE_GRID_MAIN, activation="silu", memory_config=ttnn.L1_MEMORY_CONFIG)
    s = ttnn.linear(a_l1, w_sw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
    out = ttnn.multiply_(g, s)
    ttnn.deallocate(s)
    return out
bench("gates_fused_silu_then_mul", run_fused_silu, ref_t=ref_silu_sep)

print("\n=== PART 2: FULL TRANSITION (3 linears + 2 mul) ===", flush=True)
def trans_base():
    mc = ttnn.L1_MEMORY_CONFIG
    sw = ttnn.linear(a_dram, w_sw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    gt = ttnn.linear(a_dram, w_gt, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    sw = ttnn.multiply_(gt, sw, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
    ab = ttnn.linear(a_dram, w_ab, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    b = ttnn.multiply_(sw, ab)
    ttnn.deallocate(ab)
    return b

_, ref_tr = bench("trans_base_dit_tl1", trans_base)

# Test best 2D config on full transition!
for kb in (4, 6, 8, 12):
    for gx, gy, mb, nb, sh, sw in ((12, 10, 13, 4, 1, 4), (12, 8, 16, 4, 2, 2)):
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
            in0_block_w=kb, out_subblock_h=sh, out_subblock_w=sw,
            per_core_M=mb, per_core_N=nb, transpose_mcast=False,
        )
        def run_tr(cfg=cfg):
            mc = ttnn.L1_MEMORY_CONFIG
            sw_t = ttnn.linear(a_l1, w_sw, compute_kernel_config=ckc, program_config=cfg, memory_config=mc)
            gt_t = ttnn.linear(a_l1, w_gt, compute_kernel_config=ckc, program_config=cfg, memory_config=mc)
            sw_t = ttnn.multiply_(gt_t, sw_t, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
            ab_t = ttnn.linear(a_l1, w_ab, compute_kernel_config=ckc, program_config=cfg, memory_config=mc)
            b_t = ttnn.multiply_(sw_t, ab_t)
            ttnn.deallocate(ab_t)
            return b_t
        try:
            bench(f"trans_kb{kb}_g{gx}x{gy}_s{sh}x{sw}_al1", run_tr, ref_t=ref_tr)
        except Exception as e:
            pass
