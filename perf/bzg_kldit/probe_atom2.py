#!/usr/bin/env python3
"""Round 2 probe for Atom DiT full attention/mod L1 pipeline + step_other atom_to_token at B=8."""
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

B = 8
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

print("\n=== PART 1: step_other atom_to_token (WITHOUT core_grid on batched 3D matmul!) ===", flush=True)
q_atom = to_tt(torch.randn(B, 4480, 128, dtype=torch.bfloat16) * 0.2)
w_a2t = to_tt(torch.randn(128, 768, dtype=torch.bfloat16) * 0.05)
a2t_norm = to_tt(torch.randn(B, 4480, 512, dtype=torch.bfloat16) * 0.05)

def step_a2t_base():
    a = ttnn.linear(q_atom, w_a2t, compute_kernel_config=ckc, activation="relu", core_grid=T.CORE_GRID_MAIN)
    out = ttnn.matmul(a, a2t_norm, transpose_a=True, compute_kernel_config=ckc)
    ttnn.deallocate(a)
    out2 = ttnn.permute(out, (0, 2, 1))
    ttnn.deallocate(out)
    return out2

def step_a2t_l1_only():
    a = ttnn.linear(q_atom, w_a2t, compute_kernel_config=ckc, activation="relu", core_grid=T.CORE_GRID_MAIN,
                    memory_config=ttnn.L1_MEMORY_CONFIG)
    out = ttnn.matmul(a, a2t_norm, transpose_a=True, compute_kernel_config=ckc)
    ttnn.deallocate(a)
    out2 = ttnn.permute(out, (0, 2, 1))
    ttnn.deallocate(out)
    return out2

def step_a2t_tfirst_nogrid():
    a = ttnn.linear(q_atom, w_a2t, compute_kernel_config=ckc, activation="relu", core_grid=T.CORE_GRID_MAIN,
                    memory_config=ttnn.L1_MEMORY_CONFIG)
    out = ttnn.matmul(a2t_norm, a, transpose_a=True, compute_kernel_config=ckc)
    ttnn.deallocate(a)
    return out

_, ref_a2t = bench("step_a2t_base", step_a2t_base, reps=6)
bench("step_a2t_l1_only", step_a2t_l1_only, ref_t=ref_a2t, reps=6)
bench("step_a2t_tfirst_nogrid", step_a2t_tfirst_nogrid, ref_t=ref_a2t, reps=6)
ttnn.deallocate(q_atom); ttnn.deallocate(w_a2t); ttnn.deallocate(a2t_norm)

print("\n=== PART 2: ATOM _atom_kvw FULL PIPELINE (6 calls/step, ~5.5 ms/step!) ===", flush=True)
K, W, D, H, dh, L, Wk = 140, 32, 128, 4, 32, 64, 160
F = 2 * L + K * W  # 4608
s_a = to_tt(torch.randn(B, K, W, D, dtype=torch.bfloat16) * 0.2)
zeros = to_tt(torch.zeros(B, L, D, dtype=torch.bfloat16))
kvw_w = to_tt(torch.randn(D, 3 * H * dh, dtype=torch.bfloat16) * 0.05)
kvw_b = to_tt(torch.randn(3 * H * dh, dtype=torch.bfloat16) * 0.05)
bias = to_tt(torch.randn(1, B * H * K, W, Wk, dtype=torch.bfloat16) * 0.5)

def atom_kvw_base():
    xs = ttnn.concat([zeros, ttnn.reshape(s_a, (B, K * W, D)), zeros], dim=1)
    qkv = ttnn.linear(xs, kvw_w, bias=kvw_b, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16)
    ttnn.deallocate(xs)
    q, k, v = ttnn.experimental.nlp_create_qkv_heads(ttnn.reshape(qkv, (B, 1, F, 3 * H * dh)), num_heads=H,
                                                      num_kv_heads=H, transpose_k_heads=False)
    ttnn.deallocate(qkv)
    q, k, v = (ttnn.reshape(t, (1, B * H, F, dh)) for t in (q, k, v))
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, B * H * K, W, dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                       ttnn.DRAM_MEMORY_CONFIG)
    SG.sdpa(dev, q, k, v, bias, o, W, Wk, grid, T._ATOM_KVW_CKC, dh ** -0.5, kv_window=(K, Wk, L, W))
    for t in (q, k, v):
        ttnn.deallocate(t)
    o = ttnn.experimental.nlp_concat_heads(ttnn.reshape(o, (B, H, K * W, dh)))
    return ttnn.reshape(o, (B, K, W, H * dh))

def atom_kvw_l1():
    mc = ttnn.L1_MEMORY_CONFIG
    xs = ttnn.concat([zeros, ttnn.reshape(s_a, (B, K * W, D)), zeros], dim=1, memory_config=mc)
    qkv = ttnn.linear(xs, kvw_w, bias=kvw_b, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16,
                      memory_config=mc)
    ttnn.deallocate(xs)
    q, k, v = ttnn.experimental.nlp_create_qkv_heads(ttnn.reshape(qkv, (B, 1, F, 3 * H * dh)), num_heads=H,
                                                      num_kv_heads=H, transpose_k_heads=False, memory_config=mc)
    ttnn.deallocate(qkv)
    q, k, v = (ttnn.reshape(t, (1, B * H, F, dh)) for t in (q, k, v))
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, B * H * K, W, dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    SG.sdpa(dev, q, k, v, bias, o, W, Wk, grid, T._ATOM_KVW_CKC, dh ** -0.5, kv_window=(K, Wk, L, W))
    for t in (q, k, v):
        ttnn.deallocate(t)
    o = ttnn.experimental.nlp_concat_heads(ttnn.reshape(o, (B, H, K * W, dh)), memory_config=mc)
    return ttnn.reshape(o, (B, K, W, H * dh))

def atom_kvw_l1_dram_qkv():
    mc = ttnn.L1_MEMORY_CONFIG
    xs = ttnn.concat([zeros, ttnn.reshape(s_a, (B, K * W, D)), zeros], dim=1, memory_config=mc)
    qkv = ttnn.linear(xs, kvw_w, bias=kvw_b, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16,
                      memory_config=mc)
    ttnn.deallocate(xs)
    q, k, v = ttnn.experimental.nlp_create_qkv_heads(ttnn.reshape(qkv, (B, 1, F, 3 * H * dh)), num_heads=H,
                                                      num_kv_heads=H, transpose_k_heads=False)
    ttnn.deallocate(qkv)
    q, k, v = (ttnn.reshape(t, (1, B * H, F, dh)) for t in (q, k, v))
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, B * H * K, W, dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    SG.sdpa(dev, q, k, v, bias, o, W, Wk, grid, T._ATOM_KVW_CKC, dh ** -0.5, kv_window=(K, Wk, L, W))
    for t in (q, k, v):
        ttnn.deallocate(t)
    o = ttnn.experimental.nlp_concat_heads(ttnn.reshape(o, (B, H, K * W, dh)), memory_config=mc)
    return ttnn.reshape(o, (B, K, W, H * dh))

_, ref_kvw = bench("atom_kvw_base", atom_kvw_base, reps=6)
try:
    bench("atom_kvw_all_l1", atom_kvw_l1, ref_t=ref_kvw, reps=6)
except Exception as e:
    print(f"atom_kvw_all_l1 FAILED: {e}", flush=True)
try:
    bench("atom_kvw_l1_dram_qkv", atom_kvw_l1_dram_qkv, ref_t=ref_kvw, reps=6)
except Exception as e:
    print(f"atom_kvw_l1_dram_qkv FAILED: {e}", flush=True)

# Also test atom_frame (qkv_fused_kernel_dir(frame=True)!) — NO nlp_create_qkv_heads AND NO nlp_concat_heads!
def atom_kvw_frame():
    mc = ttnn.L1_MEMORY_CONFIG
    xs = ttnn.concat([zeros, ttnn.reshape(s_a, (B, K * W, D)), zeros], dim=1, memory_config=mc)
    qkv = ttnn.linear(xs, kvw_w, bias=kvw_b, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16,
                      memory_config=mc)
    ttnn.deallocate(xs)
    qkv4 = ttnn.reshape(qkv, (B, 1, F, 3 * H * dh))
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, F, H * dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    # Wait: check atom_frame convention in sdpa_generic.py before running!
    return o

print("\n=== PART 3: ATOM _atom_mod + _gate_out L1 ===", flush=True)
t_sh = to_tt(torch.randn(B, K, W, D, dtype=torch.bfloat16) * 0.2)
t_sc = to_tt(torch.sigmoid(torch.randn(B, K, W, D, dtype=torch.bfloat16)))
w_g = to_tt(torch.randn(D, D, dtype=torch.bfloat16) * 0.05)
w_o = to_tt(torch.randn(D, D, dtype=torch.bfloat16) * 0.05)

def atom_mod_base():
    an = ttnn.layer_norm(s_a, epsilon=1e-5, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
    out = ttnn.addcmul(t_sh, an, t_sc, value=1.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(an)
    return out

def atom_mod_l1():
    an = ttnn.layer_norm(s_a, epsilon=1e-5, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
    out = ttnn.addcmul(t_sh, an, t_sc, value=1.0, memory_config=ttnn.L1_MEMORY_CONFIG)
    ttnn.deallocate(an)
    return out

_, ref_mod = bench("atom_mod_base_dram_out", atom_mod_base, reps=8)
bench("atom_mod_l1_out", atom_mod_l1, ref_t=ref_mod, reps=8)

o_l1 = to_tt(torch.randn(B, K, W, D, dtype=torch.bfloat16) * 0.2, mc=ttnn.L1_MEMORY_CONFIG)
o_dram = to_tt(ttnn.to_torch(o_l1), mc=ttnn.DRAM_MEMORY_CONFIG)
s_l1 = to_tt(ttnn.to_torch(s_a), mc=ttnn.L1_MEMORY_CONFIG)

def atom_gateout_base():
    g = ttnn.linear(s_a, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
    m = ttnn.multiply(o_dram, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], dtype=ttnn.bfloat16)
    ttnn.deallocate(g)
    x = ttnn.linear(m, w_o, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
    ttnn.deallocate(m)
    return x

def atom_gateout_l1():
    mc = ttnn.L1_MEMORY_CONFIG
    g = ttnn.linear(s_l1, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    m = ttnn.multiply(o_l1, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], dtype=ttnn.bfloat16, memory_config=mc)
    ttnn.deallocate(g)
    x = ttnn.linear(m, w_o, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
    ttnn.deallocate(m)
    return x

_, ref_go = bench("atom_gateout_base_dram", atom_gateout_base, reps=8)
bench("atom_gateout_all_l1", atom_gateout_l1, ref_t=ref_go, reps=8)
