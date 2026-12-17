#!/usr/bin/env python3
"""Op probe for mm_gres (48 calls/step) and Token DiT Transition (24 calls/step) at B=8, S=512."""
import os, sys, time, statistics
from pathlib import Path
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
from clocksample import during
import tt_bio.tenstorrent as T
from tt_bio import mm_gres, mm_gate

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
    print(f"{name:44s} med={med:.4f} ms (min={min(times):.4f}) eq={eq} max_abs={max_abs} {clk.line()}", flush=True)
    return med, res_t

# 1. mm_gres sweep at BOTH K=1024 (attn-out) and K=1536 (trans-out)
resid_dram = to_tt(torch.randn(B, S, D, dtype=torch.bfloat16) * 0.2)
gate_wide_h = torch.sigmoid(torch.randn(B, S, 48 * D, dtype=torch.bfloat16))
gate_wide = to_tt(gate_wide_h)
gate_l1 = to_tt(gate_wide_h[..., :2 * D].contiguous(), mc=ttnn.L1_MEMORY_CONFIG)
gwin_wide = (gate_wide, 0, D, None)
gwin_l1 = (gate_l1, 0, D, None)

for tag, K in (("attn_K1024", 1024), ("trans_K1536", 1536)):
    print(f"\n=== PART 1: mm_gres {tag} (24 calls/step) ===", flush=True)
    x_h = torch.randn(B, S, K, dtype=torch.bfloat16) * 0.2
    w_h = torch.randn(K, D, dtype=torch.bfloat16) * 0.05
    x_dram = to_tt(x_h)
    x_l1 = to_tt(x_h, mc=ttnn.L1_MEMORY_CONFIG)
    w_t = to_tt(w_h)

    _, ref_g = bench(f"{tag}_base_(4,4,4,1,4)_xdram_gwide",
                     lambda: mm_gres.matmul_gate_add(x_dram, w_t, None, gwin_wide, resid_dram, (4, 4, 4, 1, 4), grid, ckc))

    blks = [
        (4, 4, 4, 1, 4),
        (4, 4, 2, 1, 2),
        (4, 4, 2, 2, 2),
        (8, 4, 2, 2, 2),
        (8, 4, 2, 1, 2),
        (16, 4, 2, 2, 2),
        (4, 4, 3, 1, 3),
        (8, 4, 3, 1, 3),
        (8, 4, 4, 1, 4),
        (8, 4, 4, 2, 2),
        (8, 8, 2, 2, 2),
        (8, 8, 3, 1, 3),
        (8, 8, 4, 1, 4),
        (16, 8, 2, 2, 2),
        (16, 4, 3, 1, 3),
        (8, 16, 2, 2, 2),
    ]
    for blk in blks:
        for mode, x_in, gw in (("xl1_gwide", x_l1, gwin_wide), ("xl1_gl1", x_l1, gwin_l1)):
            nm = f"{tag}_{blk}_{mode}"
            try:
                bench(nm, lambda x_in=x_in, gw=gw, blk=blk:
                      mm_gres.matmul_gate_add(x_in, w_t, None, gw, resid_dram, blk, grid, ckc),
                      ref_t=ref_g)
            except Exception as e:
                print(f"{nm:44s} FAILED: {str(e)[:80]}", flush=True)
    ttnn.deallocate(x_dram)
    ttnn.deallocate(x_l1)
    ttnn.deallocate(w_t)

ttnn.deallocate(gate_wide)
ttnn.deallocate(gate_l1)
ttnn.deallocate(resid_dram)

# 2. Token Transition: 3 linears 768->1536 + 2 multiply_ (24 calls/step)
print("\n=== PART 2: TOKEN TRANSITION (3x 768->1536 + 2 mul, 24 calls/step) ===", flush=True)
a_h = torch.randn(B, S, D, dtype=torch.bfloat16) * 0.2
w_sw_h = torch.randn(D, 1536, dtype=torch.bfloat16) * 0.05
w_gt_h = torch.randn(D, 1536, dtype=torch.bfloat16) * 0.05
w_ab_h = torch.randn(D, 1536, dtype=torch.bfloat16) * 0.05
a_dram = to_tt(a_h)
a_l1 = to_tt(a_h, mc=ttnn.L1_MEMORY_CONFIG)
w_sw = to_tt(w_sw_h)
w_gt = to_tt(w_gt_h)
w_ab = to_tt(w_ab_h)

def trans_dit_tl1(a_in):
    mc = ttnn.L1_MEMORY_CONFIG
    sw = ttnn.linear(a_in, w_sw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    gt = ttnn.linear(a_in, w_gt, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    sw = ttnn.multiply_(gt, sw, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
    ab = ttnn.linear(a_in, w_ab, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    b = ttnn.multiply_(sw, ab)
    ttnn.deallocate(ab)
    return b

_, ref_tr = bench("trans_dit_tl1_adram", lambda: trans_dit_tl1(a_dram))
bench("trans_dit_tl1_al1", lambda: trans_dit_tl1(a_l1), ref_t=ref_tr)

# Test mm_gate (silu(a @ w_gt) * (a @ w_sw)) -> L1 + linear(a, w_ab, L1) + multiply_
for blk in ((8, 4, 8, 2, 2), (8, 8, 8, 2, 2), (8, 4, 4, 2, 2), (4, 4, 8, 2, 2), (16, 4, 8, 2, 2), (8, 8, 4, 2, 2)):
    grp = blk[2] // 2 * 32
    w12 = to_tt(mm_gate.interleave(w_gt_h, w_sw_h, grp))
    def run_mg(w12=w12, blk=blk):
        g_out = mm_gate.gated(a_l1, w12, blk, ckc, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        ab = ttnn.linear(a_l1, w_ab, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
        b = ttnn.multiply_(g_out, ab)
        ttnn.deallocate(ab)
        return b
    try:
        bench(f"trans_mmgate_{blk}_al1", run_mg, ref_t=ref_tr)
    except Exception as e:
        print(f"trans_mmgate_{blk} FAILED: {str(e)[:80]}", flush=True)
    ttnn.deallocate(w12)

# Test explicit minimal_matmul for the 3 linears
for blk in ((8, 4, 4, 2, 2), (8, 8, 4, 2, 2), (16, 4, 4, 2, 2), (16, 8, 4, 2, 2)):
    cfg = ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2],
                                   subblock_h=blk[3], subblock_w=blk[4],
                                   compute_with_storage_grid_size=ttnn.CoreCoord(12, 10))
    def run_minmm(cfg=cfg):
        mc = ttnn.L1_MEMORY_CONFIG
        sw = ttnn.experimental.minimal_matmul(a_l1, w_sw, compute_kernel_config=ckc, config=cfg, memory_config=mc)
        gt = ttnn.experimental.minimal_matmul(a_l1, w_gt, compute_kernel_config=ckc, config=cfg, memory_config=mc)
        sw = ttnn.multiply_(gt, sw, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        ab = ttnn.experimental.minimal_matmul(a_l1, w_ab, compute_kernel_config=ckc, config=cfg, memory_config=mc)
        b = ttnn.multiply_(sw, ab)
        ttnn.deallocate(ab)
        return b
    try:
        bench(f"trans_minmm_{blk}_al1", run_minmm, ref_t=ref_tr)
    except Exception as e:
        print(f"trans_minmm_{blk} FAILED: {str(e)[:80]}", flush=True)
