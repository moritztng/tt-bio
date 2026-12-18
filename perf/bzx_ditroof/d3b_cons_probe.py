"""Verify bit-exactness (incl. all 65,536 bf16 bit patterns) and traced step cost of:
1. D3b consumer-side exact bf16 sigmoid in ln_split.adaln (sig_w=True)
2. D3b consumer-side exact bf16 sigmoid in mm_gres.matmul_gate_add (sig_gate=True) + M-tail/dg=3 epilogue
3. D3e qkv projection 1D 96-core vs 2D 88-core (bit-exact K-blocking check)
"""
import json, os, time, torch, ttnn
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
from tt_bio import ln_split, mm_gres, tenstorrent as TT

def all_bf16_tensor(shape):
    n = 1
    for d in shape:
        n *= d
    u16 = torch.arange(n, dtype=torch.int64) % 65536
    raw = u16.to(torch.uint16).view(torch.bfloat16)
    # Replace NaNs with 0 for downstream matmul/LN arithmetic where NaN propagates identically anyway,
    # while keeping an exhaustive NaN-inclusive test for direct sigmoid check.
    return raw.reshape(shape)

def time_traced(dev, fn, n_iter=400, warmup=5):
    for _ in range(warmup):
        fn()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    for _ in range(10):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t0) / n_iter * 1e6
    ttnn.release_trace(dev, tid)
    return dt

def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        out = {}

        # --- 1. ln_split.adaln(sig_w=True) bit-exactness on all 65,536 bf16 bit patterns + random ---
        torch.manual_seed(0)
        a_pt = torch.randn(1, 512, 768, dtype=torch.bfloat16)
        sh_pt = torch.randn(1, 512, 768, dtype=torch.bfloat16)
        sc_pat = all_bf16_tensor((1, 512, 768))
        # Mask out NaN bit patterns only for torch.equal (NaN != NaN in torch.equal; check raw uint16 instead!)
        a_tt = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sh_tt = ttnn.from_torch(sh_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sc_tt = ttnn.from_torch(sc_pat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sc_sig = ttnn.sigmoid(sc_tt)
        y_ref = ln_split.adaln(a_tt, (sc_sig, 0, 768, None), (sh_tt, 0, 768, None))
        y_new = ln_split.adaln(a_tt, (sc_tt, 0, 768, None), (sh_tt, 0, 768, None), sig_w=True)
        ttnn.synchronize_device(dev)
        r_u16 = ttnn.to_torch(y_ref).view(torch.uint16)
        n_u16 = ttnn.to_torch(y_new).view(torch.uint16)
        # Also test non-NaN random tensor with torch.equal
        sc_rnd = ttnn.from_torch(torch.randn(1, 512, 768, dtype=torch.bfloat16) * 4.0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sc_rnd_sig = ttnn.sigmoid(sc_rnd)
        y_ref2 = ln_split.adaln(a_tt, (sc_rnd_sig, 0, 768, None), (sh_tt, 0, 768, None))
        y_new2 = ln_split.adaln(a_tt, (sc_rnd, 0, 768, None), (sh_tt, 0, 768, None), sig_w=True)
        ttnn.synchronize_device(dev)
        eq_adaln_rnd = bool(torch.equal(ttnn.to_torch(y_ref2), ttnn.to_torch(y_new2)))
        diff_pat = int((r_u16 != n_u16).sum().item())
        out["adaln_sig_w"] = {"diff_u16_all65536": diff_pat, "torch_equal_rnd": eq_adaln_rnd}
        print("ADALN sig_w:", out["adaln_sig_w"], flush=True)

        # Traced timing: 1x ttnn.sigmoid([1, 512, 36864]) vs 48x ln_split.adaln delta
        big = ttnn.from_torch(torch.randn(1, 512, 36864, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        t_sig_big = time_traced(dev, lambda: ttnn.deallocate(ttnn.sigmoid(big)), n_iter=200)
        t_adaln_off = time_traced(dev, lambda: ttnn.deallocate(ln_split.adaln(a_tt, (big, 0, 768, None), (big, 768, 768, None))), n_iter=400)
        t_adaln_on  = time_traced(dev, lambda: ttnn.deallocate(ln_split.adaln(a_tt, (big, 0, 768, None), (big, 768, 768, None), sig_w=True)), n_iter=400)
        out["adaln_timing_us"] = {
            "ttnn_sig_36864": round(t_sig_big, 2),
            "adaln_off_1call": round(t_adaln_off, 2),
            "adaln_on_1call": round(t_adaln_on, 2),
            "net_step_us": round(48 * (t_adaln_on - t_adaln_off) - t_sig_big, 2),
            "net_fold_ms_200steps": round((48 * (t_adaln_on - t_adaln_off) - t_sig_big) * 0.2, 2),
        }
        print("ADALN timing:", out["adaln_timing_us"], flush=True)

        # --- 2. mm_gres.matmul_gate_add(sig_gate=True) ---
        grid = (11, 10)
        blk = (4, 4, 3, 1, 3)
        for tag, K in (("o_proj", 1024), ("b_to_a", 1536)):
            x_tt = ttnn.from_torch(torch.randn(1, 512, K, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            w_tt = ttnn.from_torch(torch.randn(K, 768, dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            r_tt = ttnn.from_torch(torch.randn(1, 512, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            g_ref = mm_gres.matmul_gate_add(x_tt, w_tt, None, (sc_rnd_sig, 0, 768, None), r_tt, blk, grid, ckc, transpose=True, sig_gate=False)
            g_new = mm_gres.matmul_gate_add(x_tt, w_tt, None, (sc_rnd, 0, 768, None), r_tt, blk, grid, ckc, transpose=True, sig_gate=True)
            ttnn.synchronize_device(dev)
            eq_rnd = bool(torch.equal(ttnn.to_torch(g_ref), ttnn.to_torch(g_new)))
            # All 65536 bit patterns (replace NaN in u16 check via mask)
            g_ref_p = mm_gres.matmul_gate_add(x_tt, w_tt, None, (sc_sig, 0, 768, None), r_tt, blk, grid, ckc, transpose=True, sig_gate=False)
            g_new_p = mm_gres.matmul_gate_add(x_tt, w_tt, None, (sc_tt, 0, 768, None), r_tt, blk, grid, ckc, transpose=True, sig_gate=True)
            ttnn.synchronize_device(dev)
            diff_p = int((ttnn.to_torch(g_ref_p).view(torch.uint16) != ttnn.to_torch(g_new_p).view(torch.uint16)).sum().item())
            t_off = time_traced(dev, lambda: ttnn.deallocate(mm_gres.matmul_gate_add(x_tt, w_tt, None, (big, 0, 768, None), r_tt, blk, grid, ckc, transpose=True, sig_gate=False)), n_iter=400)
            t_on  = time_traced(dev, lambda: ttnn.deallocate(mm_gres.matmul_gate_add(x_tt, w_tt, None, (big, 0, 768, None), r_tt, blk, grid, ckc, transpose=True, sig_gate=True)), n_iter=400)
            out[f"mm_gres_{tag}"] = {
                "torch_equal_rnd": eq_rnd, "diff_u16_all65536": diff_p,
                "off_us": round(t_off, 2), "on_us": round(t_on, 2), "delta_us": round(t_on - t_off, 2),
            }
            print(f"MM_GRES {tag}:", out[f"mm_gres_{tag}"], flush=True)
        gres_net_step = 24 * (out["mm_gres_o_proj"]["delta_us"] + out["mm_gres_b_to_a"]["delta_us"]) - t_sig_big
        out["mm_gres_net"] = {"net_step_us": round(gres_net_step, 2), "net_fold_ms_200steps": round(gres_net_step * 0.2, 2)}
        print("MM_GRES net:", out["mm_gres_net"], flush=True)

        # --- 3. D3e: qkv [1, 512, 768] x [768, 3072] + bias -> L1 ---
        s_tt = ttnn.from_torch(torch.randn(1, 512, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        qw_tt = ttnn.from_torch(torch.randn(768, 3072, dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        qb_tt = ttnn.from_torch(torch.randn(1, 3072, dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        cg = ttnn.CoreGrid(y=10, x=11)
        q_base = ttnn.linear(s_tt, qw_tt, bias=qb_tt, compute_kernel_config=ckc, core_grid=cg, memory_config=ttnn.L1_MEMORY_CONFIG)
        q_base_pt = ttnn.to_torch(q_base)
        ttnn.deallocate(q_base)
        t_qkv_base = time_traced(dev, lambda: ttnn.deallocate(ttnn.linear(s_tt, qw_tt, bias=qb_tt, compute_kernel_config=ckc, core_grid=cg, memory_config=ttnn.L1_MEMORY_CONFIG)), n_iter=400)
        d3e = {"base_2d_88c_us": round(t_qkv_base, 2), "variants": {}}
        for name, cfg in [
            ("1d_96c_kb1_s4x1", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=1, out_subblock_h=4, out_subblock_w=1, out_block_h=16, out_block_w=1, per_core_M=16, per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=True)),
            ("1d_96c_kb2_s4x1", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=2, out_subblock_h=4, out_subblock_w=1, out_block_h=16, out_block_w=1, per_core_M=16, per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=True)),
            ("1d_96c_kb4_s4x1", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=4, out_subblock_h=4, out_subblock_w=1, out_block_h=16, out_block_w=1, per_core_M=16, per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=True)),
            ("1d_96c_kb8_s4x1", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=8, out_subblock_h=4, out_subblock_w=1, out_block_h=16, out_block_w=1, per_core_M=16, per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=True)),
            ("1d_96c_kb12_s4x1", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=12, out_subblock_h=4, out_subblock_w=1, out_block_h=16, out_block_w=1, per_core_M=16, per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=True)),
            ("1d_96c_kb24_s4x1", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=24, out_subblock_h=4, out_subblock_w=1, out_block_h=16, out_block_w=1, per_core_M=16, per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=True)),
        ]:
            try:
                q_v = ttnn.linear(s_tt, qw_tt, bias=qb_tt, compute_kernel_config=ckc, program_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                eq = bool(torch.equal(q_base_pt, ttnn.to_torch(q_v)))
                ttnn.deallocate(q_v)
                tv = time_traced(dev, lambda c=cfg: ttnn.deallocate(ttnn.linear(s_tt, qw_tt, bias=qb_tt, compute_kernel_config=ckc, program_config=c, memory_config=ttnn.L1_MEMORY_CONFIG)), n_iter=400)
                d3e["variants"][name] = {"us": round(tv, 2), "delta_us": round(tv - t_qkv_base, 2), "fold_ms": round((tv - t_qkv_base) * 24 * 0.2, 2), "torch_equal": eq}
            except Exception as e:
                d3e["variants"][name] = {"error": str(e)[:120]}
        out["d3e_qkv"] = d3e
        print("D3e QKV:", json.dumps(d3e), flush=True)

        os.makedirs("perf/bzx_ditroof/out", exist_ok=True)
        with open("perf/bzx_ditroof/out/d3b_cons_probe.json", "w") as f:
            json.dump(out, f, indent=2)
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    main()
