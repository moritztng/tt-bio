"""Traced microbench & bit-exactness check for Lever 2 (`dit_sdpa_gate`)."""
import json, os, sys, time, torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import ttnn, clocksample
from tt_bio import tenstorrent as T
from tt_bio import dit_ew_f32 as EW
from tt_bio import mm_gres as MG


def trace_us(dev, fn, n_call=8, reps=30):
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
    gen = torch.Generator().manual_seed(42)
    M, D = 512, 768
    to_dev = lambda t, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

    qkv_d = to_dev((torch.randn(1, M, 3072, generator=gen) * 0.5).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    g_d = to_dev((torch.randn(1, M, 1024, generator=gen) * 1.2).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    z_d = ttnn.from_torch((torch.randn(1, 16, M, M, generator=gen) * 0.5).contiguous(),
                          dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    b_in_l1 = to_dev(torch.randn(1, M, D, generator=gen).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    w_qkv = to_dev((torch.randn(D, 3072, generator=gen) * 0.02).to(torch.bfloat16))
    b_qkv = to_dev((torch.randn(3072, generator=gen) * 0.1).to(torch.bfloat16))
    w_g = to_dev((torch.randn(D, 1024, generator=gen) * 0.02).to(torch.bfloat16))
    w_o = to_dev((torch.randn(1024, D, generator=gen) * 0.02).to(torch.bfloat16))
    a_l1 = to_dev(torch.randn(1, M, D, generator=gen).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    so_l1 = to_dev(torch.randn(1, M, 6 * 2 * D, generator=gen).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)

    lev = ("dit_qsplit", "dit_sdpa_rd", "dit_qbox", "dit_act_l1", "dit_ew_f32",
           "dit_gres", "dit_gres_n3", "dit_gres_m2", "dit_act_l1_tok", "dit_sdpa_gate")
    with T.levers(lev):
        # 1. Parity
        o_ref = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64 ** -0.5, 16,
                                out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
        o_ref = ttnn.reshape(o_ref, (1, M, 1024))
        EW.mul_sigmoid_inplace(o_ref, g_d)
        ref_h = ttnn.to_torch(o_ref).to(torch.bfloat16)
        ttnn.deallocate(o_ref)

        o_fus = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64 ** -0.5, 16,
                                out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC,
                                memory_config=ttnn.L1_MEMORY_CONFIG, dit_gate=g_d)
        o_fus = ttnn.reshape(o_fus, (1, M, 1024))
        fus_h = ttnn.to_torch(o_fus).to(torch.bfloat16)
        ttnn.deallocate(o_fus)

        eq = bool(torch.equal(ref_h, fus_h))
        max_d = float((ref_h.float() - fus_h.float()).abs().max().item())
        print(f"Parity B=1 512: torch.equal={eq}, max_diff={max_d}")
        assert eq, f"Not bit-exact! max_diff={max_d}"

        # 2. Traced interleaved timing (ABBA)
        def run_sep():
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64 ** -0.5, 16,
                                out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
            o = ttnn.reshape(o, (1, M, 1024))
            EW.mul_sigmoid_inplace(o, g_d)
            ttnn.deallocate(o)

        def run_fus():
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64 ** -0.5, 16,
                                out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC,
                                memory_config=ttnn.L1_MEMORY_CONFIG, dit_gate=g_d)
            ttnn.deallocate(o)

        def run_chain_sep():
            qkv = ttnn.linear(b_in_l1, w_qkv, bias=b_qkv, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), z_d, 64 ** -0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(qkv)
            o = ttnn.reshape(o, (1, M, 1024))
            gt = ttnn.linear(b_in_l1, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            EW.mul_sigmoid_inplace(o, gt)
            ttnn.deallocate(gt)
            a1 = MG.matmul_gate_add(o, w_o, None, (so_l1, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
            ttnn.deallocate(o); ttnn.deallocate(a1)

        def run_chain_fus():
            qkv = ttnn.linear(b_in_l1, w_qkv, bias=b_qkv, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            gt = ttnn.linear(b_in_l1, w_g, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), z_d, 64 ** -0.5, 16, out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC, memory_config=ttnn.L1_MEMORY_CONFIG, dit_gate=gt)
            ttnn.deallocate(qkv); ttnn.deallocate(gt)
            o = ttnn.reshape(o, (1, M, 1024))
            a1 = MG.matmul_gate_add(o, w_o, None, (so_l1, 0, D, None), a_l1, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
            ttnn.deallocate(o); ttnn.deallocate(a1)

        with clocksample.during(period=0.2) as clk:
            s1 = trace_us(dev, run_sep)
            f1 = trace_us(dev, run_fus)
            f2 = trace_us(dev, run_fus)
            s2 = trace_us(dev, run_sep)
            cs1 = trace_us(dev, run_chain_sep, n_call=4, reps=25)
            cf1 = trace_us(dev, run_chain_fus, n_call=4, reps=25)
            cf2 = trace_us(dev, run_chain_fus, n_call=4, reps=25)
            cs2 = trace_us(dev, run_chain_sep, n_call=4, reps=25)

        u_sep = 0.5 * (s1 + s2)
        u_fus = 0.5 * (f1 + f2)
        u_csep = 0.5 * (cs1 + cs2)
        u_cfus = 0.5 * (cf1 + cf2)
        res = {
            "bit_exact": eq,
            "sdpa_sep_us": round(u_sep, 2),
            "sdpa_fus_us": round(u_fus, 2),
            "sdpa_delta_us": round(u_fus - u_sep, 2),
            "sdpa_delta_ms_fold": round((u_fus - u_sep) * 4.8, 2),
            "chain_sep_us": round(u_csep, 2),
            "chain_fus_us": round(u_cfus, 2),
            "chain_delta_us": round(u_cfus - u_csep, 2),
            "chain_delta_ms_fold": round((u_cfus - u_csep) * 4.8, 2),
            "aiclk": clk.summary(),
        }
        print(json.dumps(res, indent=2))
        out = os.path.join(os.path.dirname(__file__), "out/probe_dit_sdpa_gate.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as fp:
            json.dump(res, fp, indent=2)


if __name__ == "__main__":
    main()
