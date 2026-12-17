"""Exact traced step-component breakdown + host-between-steps breakdown for B=8 cfcb_512."""
import os
import sys
import time
import statistics
import subprocess
import torch
import ttnn

from tt_bio.boltz2 import (
    compute_random_augmentation,
    weighted_rigid_align,
    serial_host,
)
from tt_bio.tenstorrent import (
    get_device,
    capture_trace,
    CORE_GRID_MAIN,
    set_levers,
    _B2_BH_LEVERS_NORMAL,
)

def aiclk(chip=14):
    p = f"/sys/class/tenstorrent/tenstorrent!{chip}/tt_aiclk"
    try:
        return int(open(p).read().strip())
    except Exception:
        return -1

def time_traced(dev, name, fn, n_ops=10, reps=9):
    """Capture `n_ops` calls of `fn()` inside one trace, replay `reps` times, return median ms per call."""
    # Warmup / compile
    out = fn()
    if isinstance(out, ttnn.Tensor):
        ttnn.deallocate(out)
    elif isinstance(out, (list, tuple)):
        for x in out:
            if isinstance(x, ttnn.Tensor):
                ttnn.deallocate(x)
    ttnn.synchronize_device(dev)

    def _body():
        last = None
        for _ in range(n_ops):
            if last is not None:
                if isinstance(last, ttnn.Tensor):
                    ttnn.deallocate(last)
                elif isinstance(last, (list, tuple)):
                    for x in last:
                        if isinstance(x, ttnn.Tensor):
                            ttnn.deallocate(x)
            last = fn()
        return last

    tid, out_tr = capture_trace(dev, _body)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    clks = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        dt = (time.perf_counter() - t0) * 1000.0 / n_ops
        ts.append(dt)
        clks.append(aiclk())
    ttnn.release_trace(dev, tid)
    if isinstance(out_tr, ttnn.Tensor):
        ttnn.deallocate(out_tr)
    elif isinstance(out_tr, (list, tuple)):
        for x in out_tr:
            if isinstance(x, ttnn.Tensor):
                ttnn.deallocate(x)
    med = statistics.median(ts)
    mn = min(ts)
    print(f"  {name:34s}: med={med:7.4f} ms  min={mn:7.4f} ms  clk={statistics.median(clks):.0f}", flush=True)
    return med

def main():
    dev = get_device(trace="diffusion")
    ckc = ttnn.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    B, N_real, N_pad, S = 8, 4128, 4480, 512
    print("=== 1. HOST BETWEEN STEPS BREAKDOWN (B=8, N_real=4128, N_pad=4480) ===", flush=True)
    torch.manual_seed(0)
    coords = torch.randn(B, N_real, 3, dtype=torch.float32)
    denoised = torch.randn(B, N_real, 3, dtype=torch.float32)
    mask = torch.ones(B, N_real, dtype=torch.float32)
    w = (mask * mask).unsqueeze(-1)
    precomputed_w = (w, w.sum(dim=-2, keepdim=True))
    r_pad = torch.randn(B, N_pad, 3, dtype=torch.float32)
    times_t = torch.full((B,), 0.5, dtype=torch.float32)

    # Measure each CPU sub-op across 50 iters
    def bench_cpu(label, fn, iters=50):
        fn()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {label:38s}: med={med:6.3f} ms/step  x200={med*0.2:6.3f} s  (/8={med*0.025:6.4f} s/fold)", flush=True)
        return med

    bench_cpu("aug_bmm + center (serial_host)", lambda: (
        serial_host().__enter__(),
        (coords - coords.mean(dim=-2, keepdims=True)).bmm(torch.eye(3).expand(B, 3, 3))
    ))
    with serial_host():
        bench_cpu("weighted_rigid_align (serial_host)", lambda: weighted_rigid_align(coords, denoised, mask, mask, precomputed_w=precomputed_w))
    bench_cpu("weighted_rigid_align (default thr)", lambda: weighted_rigid_align(coords, denoised, mask, mask, precomputed_w=precomputed_w))
    bench_cpu("compute_random_augmentation (ser)", lambda: compute_random_augmentation(B))
    bench_cpu("randn([8,4128,3])", lambda: torch.randn(B, N_real, 3))
    bench_cpu("euler + precond scalar math", lambda: (
        (coords - denoised) / 1.5,
        coords + (-0.1) * ((coords - denoised) / 1.5),
        torch.nn.functional.pad(coords / 16.0, (0, 0, 0, N_pad - N_real)),
    ))

    # Measure H2D and D2H (TILED vs ROW_MAJOR untilized on-device!)
    in_r_rm = ttnn.from_torch(r_pad.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    in_times = ttnn.from_torch(times_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    out_tiled = ttnn.from_torch(r_pad, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    out_rm = ttnn.from_torch(r_pad.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=dev)

    bench_cpu("host_tt_rm + copy_h2d (r RM)", lambda: ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(r_pad.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16), in_r_rm))
    bench_cpu("host_tt + copy_h2d (times TILE)", lambda: ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(times_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), in_times))
    bench_cpu("to_torch(out TILED [8,4480,3]) -> f32", lambda: torch.Tensor(ttnn.to_torch(out_tiled)).to(torch.float32)[:, :N_real, :])
    bench_cpu("to_torch(out RM    [8,4480,3]) -> f32", lambda: torch.Tensor(ttnn.to_torch(out_rm)).to(torch.float32)[:, :N_real, :])

    # Also measure device cost of tilize and untilize in trace
    print("\n=== 2. TRACED DEVICE COST OF STEP_WRAP / UNTILIZE / ATOM_TO_TOKEN / TOKEN_TO_ATOM ===", flush=True)
    time_traced(dev, "tilize_with_zero_padding [8,4480,3]", lambda: ttnn.tilize_with_zero_padding(in_r_rm))
    time_traced(dev, "untilize [8,4480,3]", lambda: ttnn.untilize(out_tiled))
    time_traced(dev, "untilize_with_unpadding [8,4480,3]", lambda: ttnn.untilize_with_unpadding(out_tiled, [B - 1, N_pad - 1, 2]))

    # Step wrap matmuls
    q = ttnn.from_torch(torch.randn(B, N_pad, 128), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    w_a2t = ttnn.from_torch(torch.randn(128, 768), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    a2t_norm = ttnn.from_torch(torch.zeros(B, N_pad, S), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    a_mid = ttnn.from_torch(torch.randn(B, N_pad, 768), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    a_t = ttnn.from_torch(torch.randn(B, 768, S), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    a_tok = ttnn.from_torch(torch.randn(B, S, 768), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    w_t2a = ttnn.from_torch(torch.randn(768, 128), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    a2q_s = ttnn.from_torch(torch.randn(B, S, 128), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    a2q_p = ttnn.from_torch(torch.randn(B, 128, S), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    a2q_n = ttnn.from_torch(torch.randn(B, 128, N_pad), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)

    t_lin_a2t = time_traced(dev, "a2t linear [8,4480,128]->768 relu", lambda: ttnn.linear(q, w_a2t, compute_kernel_config=ckc, activation="relu", core_grid=CORE_GRID_MAIN))
    t_mm_a2t = time_traced(dev, "a2t matmul [8,768,4480]@[8,4480,512]", lambda: ttnn.matmul(a_mid, a2t_norm, transpose_a=True, compute_kernel_config=ckc))
    t_perm_a2t = time_traced(dev, "a2t permute [8,768,512]->[8,512,768]", lambda: ttnn.permute(a_t, (0, 2, 1)))
    t_lin_t2a = time_traced(dev, "t2a linear [8,512,768]->128", lambda: ttnn.linear(a_tok, w_t2a, compute_kernel_config=ckc, core_grid=CORE_GRID_MAIN))
    t_p1_t2a = time_traced(dev, "t2a permute1 [8,512,128]->[8,128,512]", lambda: ttnn.permute(a2q_s, (0, 2, 1)))
    t_mm_t2a = time_traced(dev, "t2a matmul [8,128,512]@[8,512,4480]", lambda: ttnn.matmul(a2q_p, a2t_norm, transpose_b=True, compute_kernel_config=ckc))
    t_p2_t2a = time_traced(dev, "t2a permute2 [8,128,4480]->[8,4480,128]", lambda: ttnn.permute(a2q_n, (0, 2, 1)))

    print(f"  >>> a2t matmul+perm = {t_mm_a2t + t_perm_a2t:.4f} ms/step ({(t_mm_a2t + t_perm_a2t)*0.025:.4f} s/fold)", flush=True)
    print(f"  >>> t2a perm+mm+perm = {t_p1_t2a + t_mm_t2a + t_p2_t2a:.4f} ms/step ({(t_p1_t2a + t_mm_t2a + t_p2_t2a)*0.025:.4f} s/fold)", flush=True)

    # Atom _atom_mod (LN + addcmul) and Atom _gated_residual (multiply_ SIGMOID + add_)
    print("\n=== 3. TRACED ATOM MOD & TOKEN COND LINEARS ===", flush=True)
    q_w = ttnn.from_torch(torch.randn(B, 140, 32, 128), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    q_s = ttnn.from_torch(torch.randn(B, 140, 32, 128), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    q_b = ttnn.from_torch(torch.randn(B, 140, 32, 128), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    q_l1 = ttnn.from_torch(torch.randn(B, 140, 32, 128), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    t_aln = time_traced(dev, "atom LN [8,140,32,128] -> L1", lambda: ttnn.layer_norm(q_w, epsilon=1e-5, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG))
    t_aac = time_traced(dev, "atom addcmul [8,140,32,128] -> L1", lambda: ttnn.addcmul(q_b, q_l1, q_s, value=1.0, memory_config=ttnn.L1_MEMORY_CONFIG))
    print(f"  >>> atom_mod x12 = {(t_aln + t_aac)*12:.4f} ms/step ({(t_aln + t_aac)*12*0.025:.4f} s/fold)", flush=True)

    # dit_cond_l1 linears: compare kb=2 vs kb=4, and sh DRAM vs L1
    s_hat = ttnn.from_torch(torch.randn(B, S, 768), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    w_cond = ttnn.from_torch(torch.randn(768, 1536), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    b_cond = ttnn.from_torch(torch.randn(1, 1536), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    cfg_kb2 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=2, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
    )
    cfg_kb4 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=4, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
    )
    cfg_kb6 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=6, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
    )
    cfg_kb8 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=8, out_subblock_h=1, out_subblock_w=4,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
    )
    cfg_kb4_22 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
        in0_block_w=4, out_subblock_h=2, out_subblock_w=2,
        per_core_M=13, per_core_N=4, transpose_mcast=False,
    )
    time_traced(dev, "cond [4096,768]->1536 L1 kb=2 (cur)", lambda: ttnn.linear(s_hat, w_cond, bias=b_cond, compute_kernel_config=ckc, program_config=cfg_kb2, memory_config=ttnn.L1_MEMORY_CONFIG))
    time_traced(dev, "cond [4096,768]->1536 L1 kb=4", lambda: ttnn.linear(s_hat, w_cond, bias=b_cond, compute_kernel_config=ckc, program_config=cfg_kb4, memory_config=ttnn.L1_MEMORY_CONFIG))
    time_traced(dev, "cond [4096,768]->1536 L1 kb=6", lambda: ttnn.linear(s_hat, w_cond, bias=b_cond, compute_kernel_config=ckc, program_config=cfg_kb6, memory_config=ttnn.L1_MEMORY_CONFIG))
    time_traced(dev, "cond [4096,768]->1536 L1 kb=8", lambda: ttnn.linear(s_hat, w_cond, bias=b_cond, compute_kernel_config=ckc, program_config=cfg_kb8, memory_config=ttnn.L1_MEMORY_CONFIG))
    time_traced(dev, "cond [4096,768]->1536 DRAM kb=2", lambda: ttnn.linear(s_hat, w_cond, compute_kernel_config=ckc, program_config=cfg_kb2, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    time_traced(dev, "cond [4096,768]->1536 DRAM kb=4", lambda: ttnn.linear(s_hat, w_cond, compute_kernel_config=ckc, program_config=cfg_kb4, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    time_traced(dev, "cond [4096,768]->1536 DRAM kb=6", lambda: ttnn.linear(s_hat, w_cond, compute_kernel_config=ckc, program_config=cfg_kb6, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    time_traced(dev, "cond [4096,768]->1536 DRAM kb=8", lambda: ttnn.linear(s_hat, w_cond, compute_kernel_config=ckc, program_config=cfg_kb8, memory_config=ttnn.DRAM_MEMORY_CONFIG))

    # Also test gate_proj [8,512,768]->1024 L1 and tr linears [8,512,768]->1536 L1 (stock core_grid vs explicit kb)
    w_gp = ttnn.from_torch(torch.randn(768, 1024), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    time_traced(dev, "gate_proj [4096,768]->1024 L1 stock", lambda: ttnn.linear(s_hat, w_gp, compute_kernel_config=ckc, core_grid=CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG))
    cfg_gp_kb4 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
        in0_block_w=4, out_subblock_h=1, out_subblock_w=3,
        per_core_M=13, per_core_N=3, transpose_mcast=False,
    )
    cfg_gp_kb6 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
        in0_block_w=6, out_subblock_h=1, out_subblock_w=3,
        per_core_M=13, per_core_N=3, transpose_mcast=False,
    )
    cfg_gp_kb8 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
        in0_block_w=8, out_subblock_h=1, out_subblock_w=3,
        per_core_M=13, per_core_N=3, transpose_mcast=False,
    )
    time_traced(dev, "gate_proj [4096,768]->1024 L1 11x10 kb4", lambda: ttnn.linear(s_hat, w_gp, compute_kernel_config=ckc, program_config=cfg_gp_kb4, memory_config=ttnn.L1_MEMORY_CONFIG))
    time_traced(dev, "gate_proj [4096,768]->1024 L1 11x10 kb6", lambda: ttnn.linear(s_hat, w_gp, compute_kernel_config=ckc, program_config=cfg_gp_kb6, memory_config=ttnn.L1_MEMORY_CONFIG))
    time_traced(dev, "gate_proj [4096,768]->1024 L1 11x10 kb8", lambda: ttnn.linear(s_hat, w_gp, compute_kernel_config=ckc, program_config=cfg_gp_kb8, memory_config=ttnn.L1_MEMORY_CONFIG))
    time_traced(dev, "tr_lin [4096,768]->1536 L1 stock", lambda: ttnn.linear(s_hat, w_cond, compute_kernel_config=ckc, core_grid=CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG))

    # Also test QKV [4096,768]->3072 stock vs kb=4/6/8!
    w_qkv = ttnn.from_torch(torch.randn(768, 3072), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    time_traced(dev, "qkv [4096,768]->3072 stock", lambda: ttnn.linear(s_hat, w_qkv, compute_kernel_config=ckc, core_grid=CORE_GRID_MAIN))
    for kb in (2, 4, 6, 8):
        cfg_q = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
            in0_block_w=kb, out_subblock_h=1, out_subblock_w=4,
            per_core_M=13, per_core_N=8, transpose_mcast=False,
        )
        try:
            time_traced(dev, f"qkv [4096,768]->3072 12x10 kb={kb}", lambda cfg=cfg_q: ttnn.linear(s_hat, w_qkv, compute_kernel_config=ckc, program_config=cfg))
        except Exception as e:
            print(f"  qkv kb={kb}: ERR {str(e)[:80]}", flush=True)

if __name__ == "__main__":
    main()
