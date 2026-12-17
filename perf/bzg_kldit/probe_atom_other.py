#!/usr/bin/env python3
"""Op probe for Atom DiT (12.4 ms/step) and step_other (3.2 ms/step) at B=8, S=512."""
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
    print(f"{name:44s} med={med:.4f} ms (min={min(times):.4f}) eq={eq} max_abs={max_abs} {clk.line()}", flush=True)
    return med, res_t

print("\n=== PART 1: step_other atom_to_token (1.015 ms + 0.560 ms = 1.58 ms/step) ===", flush=True)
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

def step_a2t_l1():
    a = ttnn.linear(q_atom, w_a2t, compute_kernel_config=ckc, activation="relu", core_grid=T.CORE_GRID_MAIN,
                    memory_config=ttnn.L1_MEMORY_CONFIG)
    out = ttnn.matmul(a, a2t_norm, transpose_a=True, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
    ttnn.deallocate(a)
    out2 = ttnn.permute(out, (0, 2, 1))
    ttnn.deallocate(out)
    return out2

def step_a2t_tfirst():
    # a2t_norm^T @ a directly! [8, 512, 4480] @ [8, 4480, 768] -> [8, 512, 768] (no permute!)
    a = ttnn.linear(q_atom, w_a2t, compute_kernel_config=ckc, activation="relu", core_grid=T.CORE_GRID_MAIN,
                    memory_config=ttnn.L1_MEMORY_CONFIG)
    out = ttnn.matmul(a2t_norm, a, transpose_a=True, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
    ttnn.deallocate(a)
    return out

_, ref_a2t = bench("step_a2t_base", step_a2t_base, reps=6)
bench("step_a2t_l1_grid", step_a2t_l1, ref_t=ref_a2t, reps=6)
bench("step_a2t_tfirst_l1", step_a2t_tfirst, ref_t=ref_a2t, reps=6)
ttnn.deallocate(q_atom); ttnn.deallocate(w_a2t); ttnn.deallocate(a2t_norm)

print("\n=== PART 2: ATOM DiT LINEARS (48 calls/step, ~5.0 ms/step) ===", flush=True)
# Shapes: [8, 4608, 128] @ [128, 384] (6 calls, 1.61 ms/step)
#         [8, 140, 32, 128] @ [128, 128] (18 calls, 2.54 ms/step)
#         [8, 140, 32, 128] @ [128, 256] (18 calls, 2.05 ms/step)
x_kvw = to_tt(torch.randn(B, 4608, 128, dtype=torch.bfloat16) * 0.2)
w_kvw = to_tt(torch.randn(128, 384, dtype=torch.bfloat16) * 0.05)
b_kvw = to_tt(torch.randn(384, dtype=torch.bfloat16) * 0.05)
_, ref_kvw = bench("atom_kvw_lin_dram", lambda: ttnn.linear(x_kvw, w_kvw, bias=b_kvw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN))
bench("atom_kvw_lin_l1", lambda: ttnn.linear(x_kvw, w_kvw, bias=b_kvw, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG), ref_t=ref_kvw)
for blk in ((8, 4, 4, 2, 2), (16, 4, 4, 2, 2), (16, 4, 2, 2, 2), (32, 4, 2, 2, 2), (8, 4, 2, 2, 2)):
    cfg = ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2],
                                   subblock_h=blk[3], subblock_w=blk[4],
                                   compute_with_storage_grid_size=ttnn.CoreCoord(12, 10))
    try:
        bench(f"atom_kvw_minmm_{blk}_l1",
              lambda cfg=cfg: ttnn.experimental.minimal_matmul(x_kvw, w_kvw, bias_tensor=b_kvw, compute_kernel_config=ckc, config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
              ref_t=ref_kvw)
    except Exception as e:
        pass
ttnn.deallocate(x_kvw); ttnn.deallocate(w_kvw); ttnn.deallocate(b_kvw)

x_a = to_tt(torch.randn(B, 140, 32, 128, dtype=torch.bfloat16) * 0.2)
w_128 = to_tt(torch.randn(128, 128, dtype=torch.bfloat16) * 0.05)
w_256 = to_tt(torch.randn(128, 256, dtype=torch.bfloat16) * 0.05)
_, ref_128 = bench("atom_128x128_dram", lambda: ttnn.linear(x_a, w_128, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN))
bench("atom_128x128_l1", lambda: ttnn.linear(x_a, w_128, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG), ref_t=ref_128)
for blk in ((16, 4, 2, 2, 2), (32, 4, 2, 2, 2), (16, 4, 4, 2, 2), (8, 4, 4, 2, 2)):
    cfg = ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2],
                                   subblock_h=blk[3], subblock_w=blk[4],
                                   compute_with_storage_grid_size=ttnn.CoreCoord(12, 10))
    try:
        bench(f"atom_128x128_minmm_{blk}_l1",
              lambda cfg=cfg: ttnn.experimental.minimal_matmul(x_a, w_128, compute_kernel_config=ckc, config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
              ref_t=ref_128)
    except Exception as e:
        pass

_, ref_256 = bench("atom_128x256_l1", lambda: ttnn.linear(x_a, w_256, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG))
for blk in ((16, 4, 2, 2, 2), (32, 4, 2, 2, 2), (16, 4, 4, 2, 2), (8, 4, 4, 2, 2)):
    cfg = ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2],
                                   subblock_h=blk[3], subblock_w=blk[4],
                                   compute_with_storage_grid_size=ttnn.CoreCoord(12, 10))
    try:
        bench(f"atom_128x256_minmm_{blk}_l1",
              lambda cfg=cfg: ttnn.experimental.minimal_matmul(x_a, w_256, compute_kernel_config=ckc, config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG),
              ref_t=ref_256)
    except Exception as e:
        pass
