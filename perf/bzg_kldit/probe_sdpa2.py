#!/usr/bin/env python3
"""Round 2 probe for Token Attention (qkv, sdpa, g, mul) + qkvg + ProgramConfig at B=8, S=512."""
import os, sys, time, statistics
from pathlib import Path
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
from clocksample import during
import tt_bio.tenstorrent as T
from tt_bio import sdpa_generic as SG

torch.manual_seed(0)
dev = T.get_device()
g = dev.compute_with_storage_grid_size()
grid = (int(g.x), int(g.y))
print(f"device grid={grid} visible={os.environ.get('TT_VISIBLE_DEVICES')}", flush=True)

B, S, H, DH = 8, 512, 16, 64
D = 768
HP = H * DH  # 1024
scale = 48 ** -0.5
ckc_h4 = T._SDPA32_CKC
lin_ckc = ttnn.WormholeComputeKernelConfig(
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

s_h = torch.randn(B, S, D, dtype=torch.bfloat16) * 0.2
w_qkv_h = torch.randn(D, 3 * HP, dtype=torch.bfloat16) * 0.05
b_qkv_h = torch.randn(3 * HP, dtype=torch.bfloat16) * 0.05
w_g_h = torch.randn(D, HP, dtype=torch.bfloat16) * 0.05
mask_h = torch.randn(B, H, S, S, dtype=torch.bfloat16) * 0.5

s_dram = to_tt(s_h)
s_l1 = to_tt(s_h, mc=ttnn.L1_MEMORY_CONFIG)
w_qkv = to_tt(w_qkv_h)
b_qkv = to_tt(b_qkv_h)
w_g = to_tt(w_g_h)
mask_bf16 = to_tt(mask_h)

def run_sdpa(qkv_t, mask_t, q_chunk, k_chunk, use_box, kv_res, out_mc, qbf=1):
    SG.Q_BUFFER_FLOOR = qbf
    boxes = None
    if use_box:
        bs = SG.box_split(B, H, S // q_chunk, grid[0] * grid[1])
        boxes = bs[1] if bs else None
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, S, HP]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    SG.sdpa(dev, qkv_t, qkv_t, qkv_t, mask_t, out, q_chunk, k_chunk, grid, ckc_h4, scale,
            qkv_fused=H, boxes=boxes, kv_resident=kv_res)
    SG.Q_BUFFER_FLOOR = 1
    return out

print("\n=== PART 1: QKV LINEAR (768->3072 + b) L1 + 2D CONFIG SWEEP ===", flush=True)
_, ref_qkv = bench("qkv_base_dram", lambda: ttnn.linear(s_dram, w_qkv, bias=b_qkv, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN))
bench("qkv_l1_sl1", lambda: ttnn.linear(s_l1, w_qkv, bias=b_qkv, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG), ref_t=ref_qkv)
for kb in (2, 3, 4, 6, 8, 12):
    for gx, gy, mb, nb, sh, sw in ((12, 10, 13, 8, 1, 4), (12, 8, 16, 8, 2, 2), (12, 8, 16, 8, 1, 4), (12, 8, 16, 8, 4, 1)):
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
            in0_block_w=kb, out_subblock_h=sh, out_subblock_w=sw,
            per_core_M=mb, per_core_N=nb, transpose_mcast=False,
        )
        try:
            bench(f"qkv_kb{kb}_g{gx}x{gy}_s{sh}x{sw}_l1",
                  lambda cfg=cfg: ttnn.linear(s_l1, w_qkv, bias=b_qkv, compute_kernel_config=lin_ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
                  ref_t=ref_qkv)
        except Exception as e:
            pass

print("\n=== PART 2: GATE LINEAR (768->1024) L1 + 2D CONFIG SWEEP ===", flush=True)
_, ref_g = bench("gate_base_dram", lambda: ttnn.linear(s_dram, w_g, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN))
bench("gate_l1_sl1", lambda: ttnn.linear(s_l1, w_g, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG), ref_t=ref_g)
for kb in (2, 3, 4, 6, 8, 12):
    for gx, gy, mb, nb, sh, sw in ((8, 10, 13, 4, 1, 4), (8, 8, 16, 4, 2, 2), (11, 10, 13, 3, 1, 3), (12, 10, 13, 3, 1, 3)):
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
            in0_block_w=kb, out_subblock_h=sh, out_subblock_w=sw,
            per_core_M=mb, per_core_N=nb, transpose_mcast=False,
        )
        try:
            bench(f"gate_kb{kb}_g{gx}x{gy}_s{sh}x{sw}_l1",
                  lambda cfg=cfg: ttnn.linear(s_l1, w_g, compute_kernel_config=lin_ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
                  ref_t=ref_g)
        except Exception as e:
            pass

print("\n=== PART 3: FULL ATTN SUB-PIPELINE (q256 vs q128, kvr, qbf=2) ===", flush=True)
def attn_base():
    qkv = ttnn.linear(s_dram, w_qkv, bias=b_qkv, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN)
    o = run_sdpa(ttnn.unsqueeze(qkv, 1), mask_bf16, 256, 256, False, False, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(qkv)
    o = ttnn.reshape(o, (B, S, HP))
    g = ttnn.linear(s_dram, w_g, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN)
    out = ttnn.multiply(o, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], dtype=ttnn.bfloat16)
    ttnn.deallocate(o); ttnn.deallocate(g)
    return out

def attn_opt(qc, kvr, qbf=1):
    mc = ttnn.L1_MEMORY_CONFIG
    qkv = ttnn.linear(s_l1, w_qkv, bias=b_qkv, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    o = run_sdpa(ttnn.unsqueeze(qkv, 1), mask_bf16, qc, 256, True, kvr, mc, qbf=qbf)
    ttnn.deallocate(qkv)
    o = ttnn.reshape(o, (B, S, HP))
    g = ttnn.linear(s_l1, w_g, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    out = ttnn.multiply_(o, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
    ttnn.deallocate(g)
    return out

_, ref_attn = bench("attn_base_all_dram", attn_base)
for name, qc, kvr, qbf in [
    ("attn_q256_box_kvr0_qbf1_l1", 256, False, 1),
    ("attn_q256_box_kvr1_qbf1_l1", 256, True,  1),
    ("attn_q256_box_kvr1_qbf2_l1", 256, True,  2),
    ("attn_q128_box_kvr1_qbf1_l1", 128, True,  1),
    ("attn_q128_box_kvr1_qbf2_l1", 128, True,  2),
]:
    try:
        bench(name, lambda qc=qc, kvr=kvr, qbf=qbf: attn_opt(qc, kvr, qbf), ref_t=ref_attn)
    except Exception as e:
        print(f"{name:46s} FAILED: {e}", flush=True)
