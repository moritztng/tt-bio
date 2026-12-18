"""Probe chunked L1 conditioning (C1+C2+C3+C4 + 48*ln_split + 48*mm_gres) at B=1 512 aa on Blackhole.

Tests bit-exactness (`torch.equal`) against shipped DRAM hoisted conditioning (`[1, 512, 768] x [768, 36864]`)
and measures traced device wall time per step (us) with AICLK sampled during the run.
"""
import json
import os
import sys
import time
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import ttnn
from tt_bio import tenstorrent as T
from tt_bio import ln_split as LS
from tt_bio import mm_gres as MG
from tt_bio import sig_bf16 as SB
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import clocksample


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
    M, D = 512, 768
    NL = 24
    N_ALL = NL * 2 * D  # 36864

    s_hat_h = torch.randn(1, M, D, generator=g).to(torch.bfloat16)
    s_h = torch.randn(1, M, D, generator=g).to(torch.bfloat16)
    a_h = torch.randn(1, M, D, generator=g).to(torch.bfloat16)
    o_h = torch.randn(1, M, 1024, generator=g).to(torch.bfloat16)
    b_h = torch.randn(1, M, 1536, generator=g).to(torch.bfloat16)

    w_sc_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    b_sc_h = (torch.randn(N_ALL, generator=g) * 0.1).to(torch.bfloat16)
    w_sh_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    w_so_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    b_so_h = (torch.randn(N_ALL, generator=g) * 0.1).to(torch.bfloat16)
    w_o_h = (torch.randn(1024, D, generator=g) * 0.02).to(torch.bfloat16)
    w_b_h = (torch.randn(1536, D, generator=g) * 0.02).to(torch.bfloat16)

    def to_dev(t, mc=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

    s_hat = to_dev(s_hat_h)
    s = to_dev(s_h)
    s_hat_l1 = to_dev(s_hat_h, ttnn.L1_MEMORY_CONFIG)
    s_l1 = to_dev(s_h, ttnn.L1_MEMORY_CONFIG)
    a_l1 = to_dev(a_h, ttnn.L1_MEMORY_CONFIG)
    o_l1 = to_dev(o_h, ttnn.L1_MEMORY_CONFIG)
    b_l1 = to_dev(b_h, ttnn.L1_MEMORY_CONFIG)

    w_sc = to_dev(w_sc_h)
    b_sc = to_dev(b_sc_h)
    w_sh = to_dev(w_sh_h)
    w_so = to_dev(w_so_h)
    b_so = to_dev(b_so_h)
    w_o = to_dev(w_o_h)
    w_b = to_dev(w_b_h)

    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    # 1. Shipped reference outputs
    sc_ref = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc)
    sh_ref = ttnn.linear(s_hat, w_sh, compute_kernel_config=ckc)
    so_pre_ref = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc)
    so_ref = SB.sigmoid(so_pre_ref)
    ttnn.synchronize_device(dev)

    sc_ref_h = ttnn.to_torch(sc_ref)
    sh_ref_h = ttnn.to_torch(sh_ref)
    so_ref_h = ttnn.to_torch(so_ref)

    # Check which kb matches sc_ref on a chunk [1, 512, 768] x [768, G*1536]
    print("=== Parity check vs shipped [512,768]x[768,36864] auto ===")
    G_test = 4
    N_sub = G_test * 2 * D  # 6144 (192 tiles)
    w_sub = to_dev(w_sc_h[:, :N_sub])
    b_sub = to_dev(b_sc_h[:N_sub])
    ref_sub = sc_ref_h[:, :, :N_sub]
    # auto on sub-chunk
    y_auto = ttnn.linear(s_hat, w_sub, bias=b_sub, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
    eq_auto = torch.equal(ttnn.to_torch(y_auto), ref_sub)
    max_auto = (ttnn.to_torch(y_auto).float() - ref_sub.float()).abs().max().item()
    print(f"  G=4 auto -> L1: torch.equal={eq_auto}, max_diff={max_auto}")
    ttnn.deallocate(y_auto)

    # Try explicit 2D mcast configs across kb
    matching_kbs = []
    for kb in (2,):
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(10, 8),
            in0_block_w=kb, out_subblock_h=1, out_subblock_w=4,
            per_core_M=2, per_core_N=20, transpose_mcast=False,
        )
        y = ttnn.linear(s_hat, w_sub, bias=b_sub, compute_kernel_config=ckc, program_config=cfg,
                        memory_config=ttnn.L1_MEMORY_CONFIG)
        yt = ttnn.to_torch(y)
        eq = torch.equal(yt, ref_sub)
        md = (yt.float() - ref_sub.float()).abs().max().item()
        print(f"  G=4 kb={kb:2d} (10x8 m2 n20 sb1x4) -> L1: torch.equal={eq}, max_diff={md}")
        if eq:
            matching_kbs.append(kb)
        ttnn.deallocate(y)
    ttnn.deallocate(w_sub); ttnn.deallocate(b_sub)

    # Also test fused sc+sh parity at matching kb
    kb0 = matching_kbs[0] if matching_kbs else 4
    w_cat_h = torch.cat([w_sc_h[:, :N_sub], w_sh_h[:, :N_sub]], dim=1)
    b_cat_h = torch.cat([b_sc_h[:N_sub], torch.zeros(N_sub, dtype=torch.bfloat16)], dim=0)
    w_cat = to_dev(w_cat_h); b_cat = to_dev(b_cat_h)
    cfg_cat = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 8),
        in0_block_w=kb0, out_subblock_h=1, out_subblock_w=4,
        per_core_M=2, per_core_N=36, transpose_mcast=False,
    )
    y_cat = ttnn.linear(s_hat, w_cat, bias=b_cat, compute_kernel_config=ckc, program_config=cfg_cat,
                        memory_config=ttnn.L1_MEMORY_CONFIG)
    y_cat_h = ttnn.to_torch(y_cat)
    eq_cat_sc = torch.equal(y_cat_h[:, :, :N_sub], sc_ref_h[:, :, :N_sub])
    eq_cat_sh = torch.equal(y_cat_h[:, :, N_sub:], sh_ref_h[:, :, :N_sub])
    print(f"  G=4 fused sc+sh kb={kb0}: eq_sc={eq_cat_sc}, eq_sh={eq_cat_sh}")
    ttnn.deallocate(y_cat); ttnn.deallocate(w_cat); ttnn.deallocate(b_cat)

    # Now time with ClockSampler
    cm = clocksample.during(period=0.2)
    clk = cm.__enter__()
    results = {"matching_kbs": matching_kbs}

    # Baseline: C1+C2+C3+C4 (DRAM) + 1x ln_split (DRAM cond, L1 act) + 1x mm_gres_o + 1x mm_gres_b (DRAM gate, L1 act)
    def run_c1234():
        t1 = ttnn.linear(s_hat, w_sc, bias=b_sc, compute_kernel_config=ckc)
        t2 = ttnn.linear(s_hat, w_sh, compute_kernel_config=ckc)
        t3 = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc)
        t4 = SB.sigmoid(t3)
        ttnn.deallocate(t1); ttnn.deallocate(t2); ttnn.deallocate(t3); ttnn.deallocate(t4)

    def run_c3():
        t3 = ttnn.linear(s, w_so, bias=b_so, compute_kernel_config=ckc)
        ttnn.deallocate(t3)

    def run_c4():
        t4 = SB.sigmoid(so_pre_ref)
        ttnn.deallocate(t4)

    def run_ln_dram_cond():
        y = LS.adaln(a_l1, (sc_ref, 0, D, None), (sh_ref, 0, D, None), 1e-5, sig_w=True,
                     memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
        ttnn.deallocate(y)

    def run_gres_o_dram():
        y = MG.matmul_gate_add(o_l1, w_o, None, (so_ref, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc,
                               memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
        ttnn.deallocate(y)

    def run_gres_b_dram():
        y = MG.matmul_gate_add(b_l1, w_b, None, (so_ref, D, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc,
                               memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
        ttnn.deallocate(y)

    c1234_us = trace_us(dev, run_c1234, n_call=2, reps=10)
    c3_us = trace_us(dev, run_c3, n_call=2, reps=10)
    c4_us = trace_us(dev, run_c4, n_call=2, reps=10)
    ln_dram_us = trace_us(dev, run_ln_dram_cond, n_call=16, reps=20)
    go_dram_us = trace_us(dev, run_gres_o_dram, n_call=16, reps=20)
    gb_dram_us = trace_us(dev, run_gres_b_dram, n_call=16, reps=20)

    base_step = c1234_us + 48 * ln_dram_us + 24 * (go_dram_us + gb_dram_us)
    results["base"] = {
        "c1234_us": round(c1234_us, 2), "c3_us": round(c3_us, 2), "c4_us": round(c4_us, 2),
        "ln_dram_us": round(ln_dram_us, 2), "go_dram_us": round(go_dram_us, 2), "gb_dram_us": round(gb_dram_us, 2),
        "total_step_us": round(base_step, 2),
    }
    print(f"\nBASE (DRAM cond, L1 acts): C1234={c1234_us:.1f} (C3={c3_us:.1f}, C4={c4_us:.1f}), "
          f"48*LN={48*ln_dram_us:.1f} ({ln_dram_us:.2f}/c), 24*(Go+Gb)={24*(go_dram_us+gb_dram_us):.1f} "
          f"({go_dram_us:.2f}+{gb_dram_us:.2f}) => TOTAL={base_step:.1f} us/step")

    # Consumers with L1 cond
    G_ref = 4
    sc_l1 = to_dev(sc_ref_h[:, :, :G_ref * 2 * D], ttnn.L1_MEMORY_CONFIG)
    sh_l1 = to_dev(sh_ref_h[:, :, :G_ref * 2 * D], ttnn.L1_MEMORY_CONFIG)
    so_l1 = to_dev(so_ref_h[:, :, :G_ref * 2 * D], ttnn.L1_MEMORY_CONFIG)

    # Verify bit-exactness of consumers with L1 cond!
    y_ln_d = LS.adaln(a_l1, (sc_ref, 0, D, None), (sh_ref, 0, D, None), 1e-5, sig_w=True,
                      memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
    y_ln_l = LS.adaln(a_l1, (sc_l1, 0, D, None), (sh_l1, 0, D, None), 1e-5, sig_w=True,
                      memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
    eq_ln = torch.equal(ttnn.to_torch(y_ln_d), ttnn.to_torch(y_ln_l))
    ttnn.deallocate(y_ln_d); ttnn.deallocate(y_ln_l)

    y_go_d = MG.matmul_gate_add(o_l1, w_o, None, (so_ref, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc,
                                memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
    y_go_l = MG.matmul_gate_add(o_l1, w_o, None, (so_l1, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc,
                                memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
    eq_go = torch.equal(ttnn.to_torch(y_go_d), ttnn.to_torch(y_go_l))
    ttnn.deallocate(y_go_d); ttnn.deallocate(y_go_l)
    print(f"Consumers L1 cond bit-exact: ln_split={eq_ln}, mm_gres={eq_go}")

    def run_ln_l1_cond():
        y = LS.adaln(a_l1, (sc_l1, 0, D, None), (sh_l1, 0, D, None), 1e-5, sig_w=True,
                     memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
        ttnn.deallocate(y)

    def run_gres_o_l1():
        y = MG.matmul_gate_add(o_l1, w_o, None, (so_l1, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc,
                               memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
        ttnn.deallocate(y)

    def run_gres_b_l1():
        y = MG.matmul_gate_add(b_l1, w_b, None, (so_l1, D, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc,
                               memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
        ttnn.deallocate(y)

    ln_l1_us = trace_us(dev, run_ln_l1_cond, n_call=16, reps=20)
    go_l1_us = trace_us(dev, run_gres_o_l1, n_call=16, reps=20)
    gb_l1_us = trace_us(dev, run_gres_b_l1, n_call=16, reps=20)
    results["consumers_l1"] = {
        "eq_ln": eq_ln, "eq_go": eq_go,
        "ln_l1_us": round(ln_l1_us, 2), "go_l1_us": round(go_l1_us, 2), "gb_l1_us": round(gb_l1_us, 2),
        "consumer_save_step_us": round(48 * (ln_dram_us - ln_l1_us) + 24 * (go_dram_us - go_l1_us + gb_dram_us - gb_l1_us), 2),
    }
    print(f"L1 cond consumers: 48*LN={48*ln_l1_us:.1f} ({ln_l1_us:.2f}/c), "
          f"24*(Go+Gb)={24*(go_l1_us+gb_l1_us):.1f} ({go_l1_us:.2f}+{gb_l1_us:.2f}), "
          f"consumer save={results['consumers_l1']['consumer_save_step_us']:.1f} us/step")
    ttnn.deallocate(sc_l1); ttnn.deallocate(sh_l1); ttnn.deallocate(so_l1)

    # Now sweep chunk sizes G in (1, 2, 3, 4, 6, 8) -> L1!
    results["chunks"] = {}
    for G in (1, 2, 3, 4, 6, 8):
        n_chunks = NL // G
        N_c = G * 2 * D
        Nt = N_c // 32
        w1 = to_dev(w_sc_h[:, :N_c])
        b1 = to_dev(b_sc_h[:N_c])
        w2 = to_dev(w_sh_h[:, :N_c])
        w3 = to_dev(w_so_h[:, :N_c])
        b3 = to_dev(b_so_h[:N_c])

        # Pick best grid (gx, gy=8) so per_core_M = 2 (exact for Mt=16), per_core_N = ceil(Nt / gx)
        # Try several (gx, gy, sb_w) and also auto
        best_sep = None
        for gx, gy in ((11, 8), (10, 8), (8, 8), (11, 4)):
            pm = (16 + gy - 1) // gy
            pn = (Nt + gx - 1) // gx
            # find largest sb_w <= 4 dividing pn (and pm * sb_w <= 4)
            sb_h = 1
            sb_w = max(d for d in (4, 3, 2, 1) if pn % d == 0 and sb_h * d <= 4)
            cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=kb0, out_subblock_h=sb_h, out_subblock_w=sb_w,
                per_core_M=pm, per_core_N=pn, transpose_mcast=False,
            )
            try:
                y1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg,
                                 memory_config=ttnn.L1_MEMORY_CONFIG)
                eq1 = torch.equal(ttnn.to_torch(y1), sc_ref_h[:, :, :N_c])
                ttnn.deallocate(y1)
                if not eq1:
                    continue
                def run_chunk(cfg=cfg):
                    t1 = ttnn.linear(s_hat_l1, w1, bias=b1, compute_kernel_config=ckc, program_config=cfg,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                    t2 = ttnn.linear(s_hat_l1, w2, compute_kernel_config=ckc, program_config=cfg,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                    t3 = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                    t4 = SB.sigmoid(t3, memory_config=ttnn.L1_MEMORY_CONFIG, depth=4)
                    ttnn.deallocate(t1); ttnn.deallocate(t2); ttnn.deallocate(t3); ttnn.deallocate(t4)
                us_chunk = trace_us(dev, run_chunk, n_call=4, reps=10)
                step_cond = n_chunks * us_chunk
                if best_sep is None or step_cond < best_sep["step_cond_us"]:
                    best_sep = {"grid": f"{gx}x{gy}", "pm": pm, "pn": pn, "sb": f"{sb_h}x{sb_w}",
                                "chunk_us": round(us_chunk, 2), "step_cond_us": round(step_cond, 2)}
            except Exception as e:
                pass

        # Also test fused sc+sh (1 linear [768, 2*N_c]) + so + sig_bf16
        w12 = to_dev(torch.cat([w_sc_h[:, :N_c], w_sh_h[:, :N_c]], dim=1))
        b12 = to_dev(torch.cat([b_sc_h[:N_c], torch.zeros(N_c, dtype=torch.bfloat16)], dim=0))
        best_cat = None
        Nt2 = 2 * Nt
        for gx, gy in ((11, 8), (10, 8), (8, 8)):
            pm = (16 + gy - 1) // gy
            pn2 = (Nt2 + gx - 1) // gx
            pn1 = (Nt + gx - 1) // gx
            sb_w2 = max(d for d in (4, 3, 2, 1) if pn2 % d == 0 and d <= 4)
            sb_w1 = max(d for d in (4, 3, 2, 1) if pn1 % d == 0 and d <= 4)
            cfg2 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=kb0, out_subblock_h=1, out_subblock_w=sb_w2,
                per_core_M=pm, per_core_N=pn2, transpose_mcast=False,
            )
            cfg1 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=kb0, out_subblock_h=1, out_subblock_w=sb_w1,
                per_core_M=pm, per_core_N=pn1, transpose_mcast=False,
            )
            try:
                y12 = ttnn.linear(s_hat_l1, w12, bias=b12, compute_kernel_config=ckc, program_config=cfg2,
                                  memory_config=ttnn.L1_MEMORY_CONFIG)
                y12h = ttnn.to_torch(y12)
                eq12 = (torch.equal(y12h[:, :, :N_c], sc_ref_h[:, :, :N_c]) and
                        torch.equal(y12h[:, :, N_c:], sh_ref_h[:, :, :N_c]))
                ttnn.deallocate(y12)
                pass
                def run_chunk_cat(cfg2=cfg2, cfg1=cfg1):
                    t12 = ttnn.linear(s_hat_l1, w12, bias=b12, compute_kernel_config=ckc, program_config=cfg2,
                                      memory_config=ttnn.L1_MEMORY_CONFIG)
                    t3 = ttnn.linear(s_l1, w3, bias=b3, compute_kernel_config=ckc, program_config=cfg1,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                    t4 = SB.sigmoid(t3, memory_config=ttnn.L1_MEMORY_CONFIG, depth=4)
                    ttnn.deallocate(t12); ttnn.deallocate(t3); ttnn.deallocate(t4)
                us_chunk = trace_us(dev, run_chunk_cat, n_call=4, reps=10)
                step_cond = n_chunks * us_chunk
                if best_cat is None or step_cond < best_cat["step_cond_us"]:
                    best_cat = {"grid": f"{gx}x{gy}", "chunk_us": round(us_chunk, 2),
                                "step_cond_us": round(step_cond, 2)}
            except Exception as e:
                pass

        for t in (w1, b1, w2, w3, b3, w12, b12):
            ttnn.deallocate(t)

        total_sep = (best_sep["step_cond_us"] + 48 * ln_l1_us + 24 * (go_l1_us + gb_l1_us)) if best_sep else None
        total_cat = (best_cat["step_cond_us"] + 48 * ln_l1_us + 24 * (go_l1_us + gb_l1_us)) if best_cat else None
        results["chunks"][str(G)] = {
            "sep": best_sep, "total_sep_us": round(total_sep, 2) if total_sep else 0,
            "save_sep_ms_fold": round((base_step - total_sep) * 0.2, 2) if total_sep else 0,
            "cat": best_cat, "total_cat_us": round(total_cat, 2) if total_cat else None,
            "save_cat_ms_fold": round((base_step - total_cat) * 0.2, 2) if total_cat else None,
        }
        print(f"G={G} ({n_chunks:2d} chunks, L1={3*G*1.5:.1f} MiB): "
              f"sep={best_sep['step_cond_us'] if best_sep else None} us -> total={total_sep:.1f} "
              f"(save={(base_step - total_sep)*0.2:+.1f} ms/fold) | "
              f"cat={best_cat['step_cond_us'] if best_cat else None} us -> total={total_cat} "
              f"(save={(base_step - total_cat)*0.2 if total_cat else 0:+.1f} ms/fold)")

    cm.__exit__(None, None, None)
    results["aiclk"] = clocksample.summary(clk)
    print("AICLK:", results["aiclk"])
    out_path = "perf/bzx_ditfuse/out/probe_cond_l1.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
