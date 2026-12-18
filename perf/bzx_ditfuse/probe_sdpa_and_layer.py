"""Measure exact L3+L5 delta WITH dit_qsplit+dit_sdpa_rd enabled (BH_LEVERS_NORMAL),
   plus G=6 L1 vs DRAM and sig_bf16 in-place, plus full token-DiT layer trace (L1..L9) base vs L1+m2."""
import os, sys, time, torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import ttnn, clocksample
from tt_bio import tenstorrent as T
from tt_bio import ln_split as LS
from tt_bio import mm_gres as MG
from tt_bio import sig_bf16 as SB
from tt_bio import dit_ew_f32 as EW

# Enable BH_LEVERS_NORMAL so _sdpa32_fused uses dit_qsplit + dit_sdpa_rd (q=128, 64 cores, NO_Q_SUBBLOCK_PUSH)!
T.levers(('dit_qsplit', 'dit_sdpa_rd', 'dit_qbox', 'dit_act_l1', 'dit_ew_f32', 'dit_gres', 'dit_gres_n3', 'dit_gres_m2', 'dit_act_l1_tok', 'dit_shard', 'dit_fc123g', 'dit_sig_cons', 'dit_sig_bf16', 'adaln_at')).__enter__()


def trace_us(dev, fn, n_call=8, reps=20):
    fn()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_call):
        fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t0) * 1e6 / (reps * n_call)
    ttnn.release_trace(dev, tid)
    return dt


def main():
    dev = T.get_device()
    g = torch.Generator().manual_seed(42)
    M, D = 512, 768
    to_dev = lambda t, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

    qkv_d = to_dev((torch.randn(1, M, 3072, generator=g) * 0.5).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    g_d = to_dev((torch.randn(1, M, 1024, generator=g) * 0.5).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    z_d = ttnn.from_torch((torch.randn(1, 16, M, M, generator=g) * 0.5).contiguous(),
                          dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    b_in_l1 = to_dev(torch.randn(1, M, D, generator=g).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    w_qkv = to_dev((torch.randn(D, 3072, generator=g) * 0.02).to(torch.bfloat16))
    b_qkv = to_dev((torch.randn(3072, generator=g) * 0.1).to(torch.bfloat16))
    w_g = to_dev((torch.randn(D, 1024, generator=g) * 0.02).to(torch.bfloat16))
    w_o = to_dev((torch.randn(1024, D, generator=g) * 0.02).to(torch.bfloat16))
    a_l1 = to_dev(torch.randn(1, M, D, generator=g).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    so_l1 = to_dev(torch.randn(1, M, 6 * 2 * D, generator=g).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)

    with clocksample.during(period=0.2) as clk:
        # 1. Exact L3 vs L3+L5 with BH_LEVERS_NORMAL (dit_qsplit + dit_sdpa_rd)!
        def run_sdpa():
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16,
                                ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(o)

        def run_sdpa_ew():
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16,
                                ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
            o2 = ttnn.reshape(o, (1, M, 1024))
            EW.mul_sigmoid_inplace(o2, g_d)
            ttnn.deallocate(o2)

        def run_ew_only():
            EW.mul_sigmoid_inplace(g_d, g_d)

        u_sdpa = trace_us(dev, run_sdpa)
        u_sdpa_ew = trace_us(dev, run_sdpa_ew)
        u_ew = trace_us(dev, run_ew_only, n_call=32, reps=20)
        print(f"BH_LEVERS_NORMAL: SDPA={u_sdpa:.2f} us, SDPA+EW={u_sdpa_ew:.2f} us, "
              f"delta={u_sdpa_ew-u_sdpa:.2f} us ({(u_sdpa_ew-u_sdpa)*4.8:.1f} ms/fold), EW_alone={u_ew:.2f} us")

        # Also in full attention chain: L2 qkv -> L3 sdpa -> L4 g -> L5 ew -> L6 o-proj (with vs without L5)!
        def run_attn_with_ew():
            qkv = ttnn.linear(b_in_l1, w_qkv, bias=b_qkv, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(qkv)
            o = ttnn.reshape(o, (1, M, 1024))
            gt = ttnn.linear(b_in_l1, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            EW.mul_sigmoid_inplace(o, gt)
            ttnn.deallocate(gt)
            a1 = MG.matmul_gate_add(o, w_o, None, (so_l1, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
            ttnn.deallocate(o); ttnn.deallocate(a1)

        def run_attn_no_ew():
            qkv = ttnn.linear(b_in_l1, w_qkv, bias=b_qkv, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            gt = ttnn.linear(b_in_l1, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(qkv); ttnn.deallocate(gt)
            o = ttnn.reshape(o, (1, M, 1024))
            a1 = MG.matmul_gate_add(o, w_o, None, (so_l1, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
            ttnn.deallocate(o); ttnn.deallocate(a1)

        u_aw = trace_us(dev, run_attn_with_ew, n_call=4, reps=20)
        u_an = trace_us(dev, run_attn_no_ew, n_call=4, reps=20)
        print(f"Full attn chain: with_EW={u_aw:.2f} us, without_EW={u_an:.2f} us, EW_cost={u_aw-u_an:.2f} us ({(u_aw-u_an)*4.8:.1f} ms/fold)")

        # 2. Check G=6 L1 vs G=6 DRAM (at 11x8 pm=2 pn=27 sb=1x3 kb=2) AND sig_bf16 in-place!
        s_hat_l1 = to_dev(torch.randn(1, M, D, generator=g).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
        s_l1 = to_dev(torch.randn(1, M, D, generator=g).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
        N_c = 6 * 2 * D
        w1 = to_dev((torch.randn(D, N_c, generator=g) * 0.02).to(torch.bfloat16))
        b1 = to_dev((torch.randn(N_c, generator=g) * 0.1).to(torch.bfloat16))
        w2 = to_dev((torch.randn(D, N_c, generator=g) * 0.02).to(torch.bfloat16))
        w3 = to_dev((torch.randn(D, N_c, generator=g) * 0.02).to(torch.bfloat16))
        b3 = to_dev((torch.randn(N_c, generator=g) * 0.1).to(torch.bfloat16))
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 8),
            in0_block_w=2, out_subblock_h=1, out_subblock_w=3,
            per_core_M=2, per_core_N=27, transpose_mcast=False)

        def run_g6_dram():
            t1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg)
            t2 = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg)
            t3 = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg)
            t4 = SB.sigmoid(t3)
            for t in (t1, t2, t3, t4): ttnn.deallocate(t)

        def run_g6_l1():
            t1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
            t2 = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
            t3 = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
            t4 = SB.sigmoid(t3, memory_config=ttnn.L1_MEMORY_CONFIG, depth=8)
            for t in (t1, t2, t3, t4): ttnn.deallocate(t)

        u_g6d = trace_us(dev, run_g6_dram, n_call=4, reps=10)
        u_g6l = trace_us(dev, run_g6_l1, n_call=4, reps=10)
        print(f"G=6 DRAM={4*u_g6d:.2f} us/step ({u_g6d:.2f}/ch) vs G=6 L1={4*u_g6l:.2f} us/step ({u_g6l:.2f}/ch), L1 save={4*(u_g6d-u_g6l):.2f} us/step ({4*(u_g6d-u_g6l)*0.2:.1f} ms/fold)")

        # Check G=6 L1 clash with FULL token-DiT layer (fixing tuple unpack!)
        w_s12 = to_dev((torch.randn(D, 1536, generator=g) * 0.02).to(torch.bfloat16))
        w_g12 = to_dev((torch.randn(D, 1536, generator=g) * 0.02).to(torch.bfloat16))
        w_a12 = to_dev((torch.randn(D, 1536, generator=g) * 0.02).to(torch.bfloat16))
        w_b = to_dev((torch.randn(1536, D, generator=g) * 0.02).to(torch.bfloat16))
        sc_c = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
        sh_c = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
        so_p = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
        so_c = SB.sigmoid(so_p, memory_config=ttnn.L1_MEMORY_CONFIG, depth=8)
        ttnn.deallocate(so_p)
        b_in = LS.adaln(a_l1, (sc_c, 0, D, None), (sh_c, 0, D, None), 1e-5, sig_w=True, memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
        qkv = ttnn.linear(b_in, w_qkv, bias=b_qkv, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
        o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(qkv)
        o = ttnn.reshape(o, (1, M, 1024))
        gt = ttnn.linear(b_in, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(b_in)
        EW.mul_sigmoid_inplace(o, gt)
        ttnn.deallocate(gt)
        a1 = MG.matmul_gate_add(o, w_o, None, (so_c, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
        ttnn.deallocate(o)
        t_in = LS.adaln(a1, (sc_c, D, D, None), (sh_c, D, D, None), 1e-5, sig_w=True, memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
        res = T._dit_transition_sharded(t_in, w_s12, w_g12, w_a12, w_b, ckc, None,
                                        out_fn=lambda b: MG.matmul_gate_add(b, w_b, None, (so_c, D, D, None), a1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True))
        a2 = res[0] if isinstance(res, tuple) else res
        ttnn.deallocate(t_in); ttnn.deallocate(a1); ttnn.deallocate(a2)
        for t in (sc_c, sh_c, so_c): ttnn.deallocate(t)
        ttnn.synchronize_device(dev)
        print("G=6 FULL TOKEN-DiT LAYER L1 CLASH TEST: PASS!")

    print("AICLK:", clk.summary())


if __name__ == "__main__":
    main()
