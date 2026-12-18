"""Optimize chunked L1 conditioning (G=4, 6) grids + verify zero L1 CB clash with qkv, SDPA, fc12g, mm_gres, ln_split."""
import json, os, sys, time, torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import ttnn
import clocksample
from tt_bio import tenstorrent as T
from tt_bio import ln_split as LS
from tt_bio import mm_gres as MG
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

    s_hat = to_dev(s_hat_h)
    s = to_dev(s_h)
    s_hat_l1 = to_dev(s_hat_h, ttnn.L1_MEMORY_CONFIG)
    s_l1 = to_dev(s_h, ttnn.L1_MEMORY_CONFIG)
    w_sc = to_dev(w_sc_h); b_sc = to_dev(b_sc_h)
    w_sh = to_dev(w_sh_h)
    w_so = to_dev(w_so_h); b_so = to_dev(b_so_h)

    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)

    sc_ref = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc)
    sh_ref = ttnn.linear(s_hat, w_sh, compute_kernel_config=ckc)
    so_pre_ref = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc)
    so_ref = SB.sigmoid(so_pre_ref)
    sc_ref_h = ttnn.to_torch(sc_ref)
    sh_ref_h = ttnn.to_torch(sh_ref)
    so_ref_h = ttnn.to_torch(so_ref)
    for t in (sc_ref, sh_ref, so_pre_ref, so_ref):
        ttnn.deallocate(t)

    # Also prepare full layer ops for L1 clash test: qkv, g, sdpa, fc12g, mm_gres, ln_split
    w_qkv = to_dev((torch.randn(D, 3072, generator=g) * 0.02).to(torch.bfloat16))
    b_qkv = to_dev((torch.randn(3072, generator=g) * 0.1).to(torch.bfloat16))
    w_g = to_dev((torch.randn(D, 1024, generator=g) * 0.02).to(torch.bfloat16))
    w_o = to_dev((torch.randn(1024, D, generator=g) * 0.02).to(torch.bfloat16))
    w_b = to_dev((torch.randn(1536, D, generator=g) * 0.02).to(torch.bfloat16))
    z_bias = ttnn.from_torch((torch.randn(1, 16, 512, 512, generator=g) * 0.1).contiguous(),
                             dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    a_l1 = to_dev(torch.randn(1, M, D, generator=g).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    w_s12 = to_dev((torch.randn(D, 1536, generator=g) * 0.02).to(torch.bfloat16))
    w_g12 = to_dev((torch.randn(D, 1536, generator=g) * 0.02).to(torch.bfloat16))
    w_a12 = to_dev((torch.randn(D, 1536, generator=g) * 0.02).to(torch.bfloat16))

    with clocksample.during(period=0.2) as clk:
        def run_base():
            t1 = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc)
            t2 = ttnn.linear(s_hat, w_sh, compute_kernel_config=ckc)
            t3 = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc)
            t4 = SB.sigmoid(t3)
            for t in (t1, t2, t3, t4): ttnn.deallocate(t)
        base_us = trace_us(dev, run_base, n_call=2, reps=10)
        print(f"BASE C1+C2+C3+C4 (DRAM): {base_us:.2f} us/step")

        for G in (3, 4, 6):
            n_chunks = NL // G
            N_c = G * 2 * D
            Nt = N_c // 32
            w1 = to_dev(w_sc_h[:, :N_c]); b1 = to_dev(b_sc_h[:N_c])
            w2 = to_dev(w_sh_h[:, :N_c])
            w3 = to_dev(w_so_h[:, :N_c]); b3 = to_dev(b_so_h[:N_c])

            print(f"\n--- G={G} ({n_chunks} chunks, Nt={Nt}, 3x L1={3*G*1.5:.1f} MiB) ---")
            cands = []
            for tm in (False, True):
                for gx in (8, 9, 10, 11):
                    for gy in (8, 9, 10):
                        m_dim = gx if tm else gy
                        n_dim = gy if tm else gx
                        if m_dim != 8:
                            continue  # exact M=16 -> pm=2
                        pm = 2
                        pn_min = (Nt + n_dim - 1) // n_dim
                        for sb_w in (4, 3, 2):
                            pn = ((pn_min + sb_w - 1) // sb_w) * sb_w
                            if pn * n_dim < Nt or pn > pn_min + 3:
                                continue
                            cands.append((gx, gy, pm, pn, 1, sb_w, tm))
            seen = set()
            best = None
            for gx, gy, pm, pn, sb_h, sb_w, tm in cands:
                k = (gx, gy, pm, pn, sb_h, sb_w, tm)
                if k in seen: continue
                seen.add(k)
                cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                    in0_block_w=2, out_subblock_h=sb_h, out_subblock_w=sb_w,
                    per_core_M=pm, per_core_N=pn, transpose_mcast=tm)
                try:
                    t1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                    t2 = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                    t3 = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                    eq = (torch.equal(ttnn.to_torch(t1), sc_ref_h[:, :, :N_c]) and
                          torch.equal(ttnn.to_torch(t2), sh_ref_h[:, :, :N_c]))
                    for t in (t1, t2, t3): ttnn.deallocate(t)
                    if not eq:
                        continue
                    def run_c(cfg=cfg):
                        t1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg,
                                         memory_config=ttnn.L1_MEMORY_CONFIG)
                        t2 = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg,
                                         memory_config=ttnn.L1_MEMORY_CONFIG)
                        t3 = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg,
                                         memory_config=ttnn.L1_MEMORY_CONFIG)
                        t4 = SB.sigmoid(t3, memory_config=ttnn.L1_MEMORY_CONFIG, depth=4)
                        for t in (t1, t2, t3, t4): ttnn.deallocate(t)
                    u = trace_us(dev, run_c, n_call=4, reps=10)
                    st = n_chunks * u
                    if best is None or st < best[0]:
                        best = (st, u, k, cfg)
                except Exception:
                    pass
            if best:
                st, u, k, cfg = best
                # Breakdown
                u_lin = trace_us(dev, lambda: ttnn.deallocate(ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)), n_call=4, reps=10)
                t3_tmp = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                u_sig = trace_us(dev, lambda: ttnn.deallocate(SB.sigmoid(t3_tmp, memory_config=ttnn.L1_MEMORY_CONFIG, depth=4)), n_call=4, reps=10)
                ttnn.deallocate(t3_tmp)
                print(f"  BEST: grid={k[0]}x{k[1]} pm={k[2]} pn={k[3]} sb={k[4]}x{k[5]} tm={k[6]} -> "
                      f"chunk={u:.2f} us (lin={u_lin:.2f}, sig={u_sig:.2f}) -> step={st:.2f} us "
                      f"(vs base {base_us:.2f}, delta={st-base_us:+.2f} us = {(st-base_us)*0.2:+.1f} ms/fold)")

                # L1 CLASH TEST: keep sc, sh, so live in L1 and run FULL token-DiT layer (adaln, qkv, sdpa, g, ew, mm_gres, adaln, fc12g, mm_gres)!
                sc_c = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                sh_c = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                so_p = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                so_c = SB.sigmoid(so_p, memory_config=ttnn.L1_MEMORY_CONFIG, depth=4)
                ttnn.deallocate(so_p)
                try:
                    b_in = LS.adaln(a_l1, (sc_c, 0, D, None), (sh_c, 0, D, None), 1e-5, sig_w=True, memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
                    qkv = ttnn.linear(b_in, w_qkv, bias=b_qkv, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
                    o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), z_bias, 64 ** -0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(qkv)
                    o = ttnn.reshape(o, (1, 512, 1024))
                    gt = ttnn.linear(b_in, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(b_in)
                    EW.mul_sigmoid_inplace(o, gt)
                    ttnn.deallocate(gt)
                    a1 = MG.matmul_gate_add(o, w_o, None, (so_c, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
                    ttnn.deallocate(o)
                    t_in = LS.adaln(a1, (sc_c, D, D, None), (sh_c, D, D, None), 1e-5, sig_w=True, memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
                    a2 = T._dit_transition_sharded(t_in, w_s12, w_g12, w_a12, w_b, ckc, None,
                                                   out_fn=lambda b: MG.matmul_gate_add(b, w_b, None, (so_c, D, D, None), a1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True))
                    ttnn.deallocate(t_in); ttnn.deallocate(a1); ttnn.deallocate(a2)
                    ttnn.synchronize_device(dev)
                    print(f"  L1 CLASH TEST (full token-DiT layer with sc+sh+so live in L1): PASS!")
                except Exception as e:
                    print(f"  L1 CLASH TEST FAILED: {e}")
                for t in (sc_c, sh_c, so_c): ttnn.deallocate(t)
            for t in (w1, b1, w2, w3, b3): ttnn.deallocate(t)

    print("AICLK:", clk.summary)


if __name__ == "__main__":
    main()
