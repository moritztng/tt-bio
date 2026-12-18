"""1) Compare DRAM vs L1 for G=6/8/12 conditioning at 11x8 pm=2 kb=2 + in-place sig_bf16.
   2) Check exact fp32->bf16 rounding of pack_tile in sdpa_generic (trunc vs RNE) for bit-exact dit_sdpa_gate."""
import os, sys, time, torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import ttnn, clocksample
from tt_bio import tenstorrent as T
from tt_bio import sig_bf16 as SB
from tt_bio import dit_ew_f32 as EW


def trace_us(dev, fn, n_call=4, reps=20):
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
    M, D, NL = 512, 768, 24
    N_ALL = NL * 2 * D
    to_dev = lambda t, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

    s_hat_h = torch.randn(1, M, D, generator=g).to(torch.bfloat16)
    s_h = torch.randn(1, M, D, generator=g).to(torch.bfloat16)
    w_sc_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    b_sc_h = (torch.randn(N_ALL, generator=g) * 0.1).to(torch.bfloat16)
    w_sh_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    w_so_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    b_so_h = (torch.randn(N_ALL, generator=g) * 0.1).to(torch.bfloat16)

    s_hat = to_dev(s_hat_h); s = to_dev(s_h)
    s_hat_l1 = to_dev(s_hat_h, ttnn.L1_MEMORY_CONFIG); s_l1 = to_dev(s_h, ttnn.L1_MEMORY_CONFIG)
    w_sc = to_dev(w_sc_h); b_sc = to_dev(b_sc_h); w_sh = to_dev(w_sh_h)
    w_so = to_dev(w_so_h); b_so = to_dev(b_so_h)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)

    sc_ref = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc)
    so_pre_ref = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc)
    so_ref = SB.sigmoid(so_pre_ref)
    sc_ref_h = ttnn.to_torch(sc_ref)
    so_ref_h = ttnn.to_torch(so_ref)
    for t in (sc_ref, so_pre_ref, so_ref): ttnn.deallocate(t)

    with clocksample.during(period=0.2) as clk:
        # A. Test 1-chunk DRAM (G=24) with explicit 11x8 pm=2 kb=2 vs auto DRAM!
        # Nt = 1152 -> 1152 / 11 = 104.7 -> pn=105 (sb=1x3) or 1152 / 10 = 116 (sb=1x4) or 1152 / 9 = 128 (sb=1x4)
        def run_base():
            t1 = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc)
            t2 = ttnn.linear(s_hat, w_sh, compute_kernel_config=ckc)
            t3 = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc)
            t4 = SB.sigmoid(t3)
            for t in (t1, t2, t3, t4): ttnn.deallocate(t)
        base_us = trace_us(dev, run_base, n_call=2, reps=10)
        print(f"BASE auto DRAM (C1+C2+C3+C4): {base_us:.2f} us")

        for gx, gy, pn, sbw in ((11, 8, 105, 3), (11, 8, 108, 4), (10, 8, 116, 4), (9, 8, 128, 4)):
            cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=2, out_subblock_h=1, out_subblock_w=sbw,
                per_core_M=2, per_core_N=pn, transpose_mcast=False)
            try:
                t1 = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc, program_config=cfg)
                eq = torch.equal(ttnn.to_torch(t1), sc_ref_h)
                ttnn.deallocate(t1)
                def run_d(cfg=cfg):
                    t1 = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc, program_config=cfg)
                    t2 = ttnn.linear(s_hat, w_sh, compute_kernel_config=ckc, program_config=cfg)
                    t3 = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc, program_config=cfg)
                    t4 = SB.sigmoid(t3)
                    for t in (t1, t2, t3, t4): ttnn.deallocate(t)
                u = trace_us(dev, run_d, n_call=2, reps=10)
                print(f"  G=24 DRAM {gx}x{gy} pm=2 pn={pn} sb=1x{sbw}: eq={eq}, step={u:.2f} us (delta={u-base_us:+.2f} = {(u-base_us)*0.2:+.1f} ms)")
            except Exception as e:
                print(f"  G=24 DRAM {gx}x{gy} pn={pn} ERR: {str(e).splitlines()[0]}")

        # B. Test G=6 and G=8 L1 with sig_bf16 IN-PLACE (reuse t3 as out!)
        for G, gx, gy, pn, sbw in ((6, 11, 8, 27, 3), (6, 11, 8, 28, 4), (6, 9, 8, 32, 4), (8, 11, 8, 36, 4)):
            n_chunks = NL // G
            N_c = G * 2 * D
            w1 = to_dev(w_sc_h[:, :N_c]); b1 = to_dev(b_sc_h[:N_c])
            w2 = to_dev(w_sh_h[:, :N_c])
            w3 = to_dev(w_so_h[:, :N_c]); b3 = to_dev(b_so_h[:N_c])
            cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=2, out_subblock_h=1, out_subblock_w=sbw,
                per_core_M=2, per_core_N=pn, transpose_mcast=False)
            try:
                t1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                eq1 = torch.equal(ttnn.to_torch(t1), sc_ref_h[:, :, :N_c])
                ttnn.deallocate(t1)
                def run_l1(cfg=cfg, depth=8):
                    t1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                    t2 = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                    t3 = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                    t4 = SB.sigmoid(t3, memory_config=ttnn.L1_MEMORY_CONFIG, depth=depth)
                    for t in (t1, t2, t3, t4): ttnn.deallocate(t)
                u = trace_us(dev, run_l1, n_call=4, reps=10)
                st = n_chunks * u
                print(f"  G={G} L1 {gx}x{gy} pm=2 pn={pn} sb=1x{sbw}: eq={eq1}, chunk={u:.2f}, step={st:.2f} us (delta={st-base_us:+.2f} = {(st-base_us)*0.2:+.1f} ms)")
            except Exception as e:
                print(f"  G={G} L1 {gx}x{gy} pn={pn} ERR: {str(e).splitlines()[0]}")
            for t in (w1, b1, w2, w3, b3): ttnn.deallocate(t)

        # C. Check SDPA fp32->bf16 packer rounding: compare fp32 SDPA output rounded via trunc vs RNE against bf16 SDPA output!
        qkv_h = (torch.randn(1, 512, 3072, generator=g) * 0.5).to(torch.bfloat16)
        z_h = (torch.randn(1, 16, 512, 512, generator=g) * 0.5).to(torch.bfloat16)
        qkv_d = to_dev(qkv_h, ttnn.L1_MEMORY_CONFIG)
        z_d = ttnn.from_torch(z_h.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        o_bf = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
        o_f32 = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.float32, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ob = ttnn.to_torch(o_bf)
        of = ttnn.to_torch(o_f32)
        # RNE in torch is of.to(torch.bfloat16); trunc is shifting mantissa bits off
        of_rne = of.to(torch.bfloat16)
        of_i32 = of.view(torch.int32)
        of_trunc = (of_i32 & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
        n_tot = ob.numel()
        m_rne = (ob != of_rne).sum().item()
        m_tr = (ob != of_trunc).sum().item()
        print(f"\nSDPA fp32->bf16 pack_tile check ({n_tot} elems): mismatch vs RNE={m_rne}, mismatch vs TRUNC={m_tr}")
        # Also time standalone SDPA + EW pair in trace
        g_d = to_dev((torch.randn(1, 512, 1024, generator=g) * 0.5).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
        def run_sdpa():
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(o)
        def run_sdpa_ew():
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64**-0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
            o2 = ttnn.reshape(o, (1, 512, 1024))
            EW.mul_sigmoid_inplace(o2, g_d)
            ttnn.deallocate(o2)
        u_sdpa = trace_us(dev, run_sdpa, n_call=8, reps=20)
        u_sdpa_ew = trace_us(dev, run_sdpa_ew, n_call=8, reps=20)
        print(f"SDPA alone={u_sdpa:.2f} us, SDPA+mul_sigmoid={u_sdpa_ew:.2f} us, diff={u_sdpa_ew-u_sdpa:.2f} us ({(u_sdpa_ew-u_sdpa)*4.8:.1f} ms/fold)")
    print("AICLK:", clk.summary())


if __name__ == "__main__":
    main()
