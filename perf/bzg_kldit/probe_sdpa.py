#!/usr/bin/env python3
"""Op probe for Token DiT SDPA + Attention L1 pipeline at B=8, S=512 on BH Galaxy (12x10)."""
import os, sys, time, statistics, json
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
scale = 48 ** -0.5  # Boltz-2 head_dim=48, padded_head_dim=64
ckc_h4 = T._SDPA32_CKC
ckc_h2 = T._DIT_QKVF_CKC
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
    print(f"{name:42s} med={med:.4f} ms (min={min(times):.4f}) eq={eq} max_abs={max_abs} {clk.line()}", flush=True)
    return med, res_t

# 1. Isolated _sdpa32_fused sweep
qkv_h = torch.randn(B, 1, S, 3 * HP, dtype=torch.bfloat16) * 0.2
mask_h = torch.randn(B, H, S, S, dtype=torch.bfloat16) * 0.5
qkv_dram = to_tt(qkv_h)
qkv_l1 = to_tt(qkv_h, mc=ttnn.L1_MEMORY_CONFIG)
mask_bf16 = to_tt(mask_h)
mask_bfp8 = to_tt(mask_h, dt=ttnn.bfloat8_b)

def run_sdpa(qkv_t, mask_t, q_chunk, k_chunk, use_box, kv_res, out_mc, ckc=ckc_h4):
    boxes = None
    if use_box:
        bs = SG.box_split(B, H, S // q_chunk, grid[0] * grid[1])
        boxes = bs[1] if bs else None
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, S, HP]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    SG.sdpa(dev, qkv_t, qkv_t, qkv_t, mask_t, out, q_chunk, k_chunk, grid, ckc, scale,
            qkv_fused=H, boxes=boxes, kv_resident=kv_res)
    return out

print("\n=== PART 1: ISOLATED TOKEN SDPA (24 calls/step) ===", flush=True)
base_ms, ref_sdpa = bench("sdpa_base_q256_k256_nobox_dram",
                          lambda: run_sdpa(qkv_dram, mask_bf16, 256, 256, False, False, ttnn.DRAM_MEMORY_CONFIG))

configs = [
    ("sdpa_q256_k256_box_dram",      qkv_dram, mask_bf16, 256, 256, True,  False, ttnn.DRAM_MEMORY_CONFIG, ckc_h4),
    ("sdpa_q128_k256_box_dram",      qkv_dram, mask_bf16, 128, 256, True,  False, ttnn.DRAM_MEMORY_CONFIG, ckc_h4),
    ("sdpa_q128_k256_box_kvres",     qkv_dram, mask_bf16, 128, 256, True,  True,  ttnn.DRAM_MEMORY_CONFIG, ckc_h4),
    ("sdpa_q64_k256_box_dram",       qkv_dram, mask_bf16,  64, 256, True,  False, ttnn.DRAM_MEMORY_CONFIG, ckc_h4),
    ("sdpa_q64_k256_box_kvres",      qkv_dram, mask_bf16,  64, 256, True,  True,  ttnn.DRAM_MEMORY_CONFIG, ckc_h4),
    ("sdpa_q128_k256_box_l1in_l1out",qkv_l1,   mask_bf16, 128, 256, True,  False, ttnn.L1_MEMORY_CONFIG,   ckc_h4),
    ("sdpa_q128_k256_box_kvr_l1io",  qkv_l1,   mask_bf16, 128, 256, True,  True,  ttnn.L1_MEMORY_CONFIG,   ckc_h4),
    ("sdpa_q64_k256_box_kvr_l1io",   qkv_l1,   mask_bf16,  64, 256, True,  True,  ttnn.L1_MEMORY_CONFIG,   ckc_h4),
    ("sdpa_q256_k256_box_l1io",      qkv_l1,   mask_bf16, 256, 256, True,  False, ttnn.L1_MEMORY_CONFIG,   ckc_h4),
    ("sdpa_q128_k128_box_dram",      qkv_dram, mask_bf16, 128, 128, True,  False, ttnn.DRAM_MEMORY_CONFIG, ckc_h4),
    ("sdpa_q128_k512_box_l1io",      qkv_l1,   mask_bf16, 128, 512, True,  False, ttnn.L1_MEMORY_CONFIG,   ckc_h4),
    ("sdpa_q128_k256_box_hifi2_l1io",qkv_l1,   mask_bf16, 128, 256, True,  True,  ttnn.L1_MEMORY_CONFIG,   ckc_h2),
    ("sdpa_q128_k256_box_mask8_l1io",qkv_l1,   mask_bfp8, 128, 256, True,  True,  ttnn.L1_MEMORY_CONFIG,   ckc_h4),
]
for name, q_t, m_t, qc, kc, bx, kvr, omc, ck in configs:
    try:
        bench(name, lambda q_t=q_t, m_t=m_t, qc=qc, kc=kc, bx=bx, kvr=kvr, omc=omc, ck=ck:
              run_sdpa(q_t, m_t, qc, kc, bx, kvr, omc, ck), ref_t=ref_sdpa)
    except Exception as e:
        print(f"{name:42s} FAILED: {e}", flush=True)

ttnn.deallocate(qkv_dram)
ttnn.deallocate(qkv_l1)

# 2. Full Attention sub-pipeline: qkv + sdpa + gate_proj + multiply(o, sigmoid(g))
print("\n=== PART 2: FULL ATTN SUB-PIPELINE (qkv + sdpa + g + mul, 24 calls/step) ===", flush=True)
s_dram = to_tt(torch.randn(B, S, D, dtype=torch.bfloat16) * 0.2)
s_l1 = to_tt(ttnn.to_torch(s_dram), mc=ttnn.L1_MEMORY_CONFIG)
w_qkv = to_tt(torch.randn(D, 3 * HP, dtype=torch.bfloat16) * 0.05)
b_qkv = to_tt(torch.randn(3 * HP, dtype=torch.bfloat16) * 0.05)
w_g = to_tt(torch.randn(D, HP, dtype=torch.bfloat16) * 0.05)

def attn_base():
    qkv = ttnn.linear(s_dram, w_qkv, bias=b_qkv, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN)
    o = run_sdpa(ttnn.unsqueeze(qkv, 1), mask_bf16, 256, 256, False, False, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(qkv)
    o = ttnn.reshape(o, (B, S, HP))
    g = ttnn.linear(s_dram, w_g, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN)
    out = ttnn.multiply(o, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], dtype=ttnn.bfloat16)
    ttnn.deallocate(o)
    ttnn.deallocate(g)
    return out

def attn_opt(s_in, qc, kvr, m_t, l1_qkv=True, l1_og=True, inplace_mul=True):
    mc_qkv = ttnn.L1_MEMORY_CONFIG if l1_qkv else ttnn.DRAM_MEMORY_CONFIG
    mc_og = ttnn.L1_MEMORY_CONFIG if l1_og else ttnn.DRAM_MEMORY_CONFIG
    qkv = ttnn.linear(s_in, w_qkv, bias=b_qkv, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc_qkv)
    o = run_sdpa(ttnn.unsqueeze(qkv, 1), m_t, qc, 256, True, kvr, mc_og)
    ttnn.deallocate(qkv)
    o = ttnn.reshape(o, (B, S, HP))
    g = ttnn.linear(s_in, w_g, compute_kernel_config=lin_ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc_og)
    if inplace_mul:
        out = ttnn.multiply_(o, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(g)
    else:
        out = ttnn.multiply(o, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], dtype=ttnn.bfloat16, memory_config=mc_og)
        ttnn.deallocate(o)
        ttnn.deallocate(g)
    return out

_, ref_attn = bench("attn_base_all_dram", attn_base)
for name, fn in [
    ("attn_q128_kvr_l1all_s_dram", lambda: attn_opt(s_dram, 128, True, mask_bf16)),
    ("attn_q128_kvr_l1all_s_l1",   lambda: attn_opt(s_l1,   128, True, mask_bf16)),
    ("attn_q64_kvr_l1all_s_l1",    lambda: attn_opt(s_l1,    64, True, mask_bf16)),
    ("attn_q128_kvr_mask8_l1_sl1", lambda: attn_opt(s_l1,   128, True, mask_bfp8)),
]:
    try:
        bench(name, fn, ref_t=ref_attn)
    except Exception as e:
        print(f"{name:42s} FAILED: {e}", flush=True)
