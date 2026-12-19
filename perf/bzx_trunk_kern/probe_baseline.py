"""Baseline op_probe for BZX L3 (TriMul + TriAtt) on Boltz-2 512 / c_z 128 / H=4."""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, trimul_tail, bmm_res, permute_back_pk, triatt_ln, triatt_sdpa_tail, triatt_qkv

N, C, H, DH = 512, 128, 4, 32

def clk_path():
    from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
    nodes = umd_index_to_dev_node()
    idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", "0"))[0]
    return f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"

CLK_P = clk_path()
def clk():
    with open(CLK_P) as f:
        return int(f.read())

def bench(dev, fn, warm=2, reps=10, inner=4):
    for _ in range(warm):
        fn()
    ttnn.synchronize_device(dev)
    ts, cs = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        cs.append(clk())
        ts.append((t1 - t0) * 1e6 / inner)
    return dict(med_us=round(statistics.median(ts), 1), min_us=round(min(ts), 1),
                max_us=round(max(ts), 1), clk_med=int(statistics.median(cs)), clk_min=min(cs))

def main():
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    print(json.dumps(dict(grid=grid, free_l1=triatt_qkv._free_l1(dev), arch=T.arch_name())), flush=True)

    gen = torch.Generator().manual_seed(1234)
    rand = lambda *s: torch.randn(*s, generator=gen)
    z_t = rand(1, N, N, C).bfloat16().float()
    mask_t = torch.ones(1, N, N, dtype=torch.float32)
    mask_t[:, 480:, :] = 0.0
    mask_t[:, :, 480:] = 0.0
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    mask = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def mk_tm_w():
        return {
            "norm_in.weight": (1 + rand(C) / 10).bfloat16().float(),
            "norm_in.bias": (rand(C) / 10).bfloat16().float(),
            "p_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(),
            "g_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(),
            "norm_out.weight": (1 + rand(C) / 10).bfloat16().float(),
            "norm_out.bias": (rand(C) / 10).bfloat16().float(),
            "p_out.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "g_out.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }

    def mk_ta_w():
        w = {
            "layer_norm.weight": (1 + rand(C) / 10).bfloat16().float(),
            "layer_norm.bias": (rand(C) / 10).bfloat16().float(),
            "linear.weight": (rand(H, C) / C**0.5).bfloat16().float(),
            "linear_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "linear_g.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }
        for k in ("linear_q.weight", "linear_k.weight", "linear_v.weight"):
            w[k] = (rand(C, C) / C**0.5).bfloat16().float()
        return w

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        tm_out = T.TriangleMultiplication(False, mk_tm_w(), cfg)
        tm_in  = T.TriangleMultiplication(True,  mk_tm_w(), cfg)
        tm_out.mask01 = True
        tm_in.mask01 = True
        ta_st  = T.TriangleAttention(DH, H, False, mk_ta_w(), cfg)
        ta_en  = T.TriangleAttention(DH, H, True,  mk_ta_w(), cfg)

        # 1. TriMul per-stage breakdown + bfp8-b screen (both sp2 L1-out and res_a DRAM-out)
        z = ttnn.clone(base)
        for tag, m, defer_a, defer_b in [("out", tm_out, False, True), ("in", tm_in, True, False)]:
            m(z, mask, add_to_input=True)
            ttnn.synchronize_device(dev)
            r_full = bench(dev, lambda m=m: m(z, mask, add_to_input=True), warm=2, reps=10, inner=4)
            wts = m._t1_w[(False, 0)]
            ckc_t = T._mm_generic.ckc_args(m.compute_kernel_config)
            def run_t1():
                aa, bb, gg = trimul_tail.fused_in_ln(
                    z, m.in_norm_weight, m.in_norm_bias, *wts[:2], wts[2] or m.g_out_weight,
                    ckc_t, grid, mask=mask)
                ttnn.deallocate(aa); ttnn.deallocate(bb); ttnn.deallocate(gg)
            r_t1 = bench(dev, run_t1, warm=2, reps=10, inner=2)

            a, b, g_out = trimul_tail.fused_in_ln(
                z, m.in_norm_weight, m.in_norm_bias, *wts[:2], wts[2] or m.g_out_weight,
                ckc_t, grid, mask=mask)
            ttnn.synchronize_device(dev)
            out_l1_share = T._l1_bank_share(a.shape, 1) // 1024 * 1088
            live_free = triatt_qkv._free_l1(dev) - out_l1_share
            sp, dep, ad, ag, bud = ((2, 1, 2, 4, min(580 * 1024, live_free)) if defer_a
                                    else (2, 2, 1, 0, min(602000, live_free)))
            b_b8 = ttnn.typecast(b, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)

            def run_sp2(bb_t, fid=None):
                ckc_b = T._trimul_bres_ckc(m.compute_kernel_config) if fid is None else ttnn.init_device_compute_kernel_config(
                    dev.arch(), math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=True)
                xx = bmm_res.matmul(
                    a, bb_t, compute_kernel_config=ckc_b,
                    transpose_a=defer_a, transpose_b=defer_b, split=sp, budget=bud, depth=dep,
                    tail_split=4, a_depth=ad, ta_ag=ag,
                    out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                assert xx is not None
                ttnn.deallocate(xx)

            def run_ra(bb_t, fid=None):
                ckc_b = T._trimul_bres_ckc(m.compute_kernel_config) if fid is None else ttnn.init_device_compute_kernel_config(
                    dev.arch(), math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=True)
                xx = bmm_res.matmul(
                    a, bb_t, compute_kernel_config=ckc_b,
                    transpose_a=defer_a, transpose_b=defer_b, budget=triatt_qkv._free_l1(dev), depth=2,
                    tail_split=2, tail_n_split=4, l1_rot=True, res_a=True, a_chunk_rows=4,
                    a_pace=0 if defer_a else 4, ag_raw=2 if defer_a else None, b_pace=8 if defer_a else 0,
                    out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)
                assert xx is not None
                ttnn.deallocate(xx)

            r_sp2_bf16 = bench(dev, lambda: run_sp2(b), warm=2, reps=10, inner=2)
            r_sp2_bfp8 = bench(dev, lambda: run_sp2(b_b8), warm=2, reps=10, inner=2)
            r_ra_bf16  = bench(dev, lambda: run_ra(b), warm=2, reps=10, inner=2)
            r_ra_bfp8  = bench(dev, lambda: run_ra(b_b8), warm=2, reps=10, inner=2)
            ttnn.deallocate(b_b8)

            x_l1 = bmm_res.matmul(
                a, b, compute_kernel_config=T._trimul_bres_ckc(m.compute_kernel_config),
                transpose_a=defer_a, transpose_b=defer_b, split=sp, budget=bud, depth=dep,
                tail_split=4, a_depth=ad, ta_ag=ag,
                out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(a); ttnn.deallocate(b)
            y_l1 = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, N, N, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
            r_pb = bench(dev, lambda: permute_back_pk.permute_back_pk(x_l1, y_l1, grid, 0), warm=2, reps=10, inner=4)
            ttnn.deallocate(x_l1)
            r_t2 = bench(dev, lambda: trimul_tail.fused_tail_ln(
                y_l1, m.out_norm_weight, m.out_norm_bias, m.out_p_weight, g_out, z,
                ckc_t, grid), warm=2, reps=10, inner=4)
            ttnn.deallocate(y_l1); ttnn.deallocate(g_out)
            print(json.dumps(dict(op=f"trimul_stages_{tag}", full=r_full, live_free=live_free,
                                  t1=r_t1, sp2_bf16=r_sp2_bf16, sp2_bfp8=r_sp2_bfp8,
                                  ra_bf16=r_ra_bf16, ra_bfp8=r_ra_bfp8, pb=r_pb, t2=r_t2)), flush=True)
        ttnn.deallocate(z)

        # 2. TriAtt pair + per-stage + ablations
        x = ttnn.clone(base)
        def call_ta_pair():
            zt = []
            try:
                y = ta_st(x, None, add_to_input=True, zt=zt)
                y = ta_en(y, None, add_to_input=True, zt=zt)
            finally:
                for t in zt:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        ttnn.deallocate(t)
            return y
        ln0, st0 = list(triatt_ln.STATS), list(triatt_sdpa_tail.STATS)
        call_ta_pair()
        ttnn.synchronize_device(dev)
        ln1, st1 = list(triatt_ln.STATS), list(triatt_sdpa_tail.STATS)
        r_ta = bench(dev, call_ta_pair, warm=2, reps=10, inner=4)
        print(json.dumps(dict(op="triatt_pair", ln_delta=[b-a for a,b in zip(ln0,ln1)],
                              sdpa_tail_delta=[b-a for a,b in zip(st0,st1)], **r_ta)), flush=True)

        for tag, m, ending in [("start", ta_st, False), ("end", ta_en, True)]:
            ln_out = triatt_ln.ln_qkvgb_heads(
                x, m.layer_norm_weight, m.layer_norm_bias, m.qkvgb_weight,
                T._mm_generic.ckc_args(m.compute_kernel_config), H, DH, H, grid,
                pitch=False, bias_heads=True, l1_outs="qgb")
            (q_t, k_t, v_t), g_t, b_t = ln_out
            b_t = ttnn.typecast(b_t, ttnn.bfloat8_b, memory_config=b_t.memory_config())
            ttnn.synchronize_device(dev)
            t_zt = triatt_qkv.tail_zt_alloc(x)
            r_sdpa = bench(dev, lambda: triatt_sdpa_tail.sdpa_tail(
                q_t, k_t, v_t, b_t, g_t, m.o_weight, x, t_zt, m.scale ** -1,
                rows=None, out_t=True, ending=ending), warm=2, reps=10, inner=4)
            r_sdpa_lofi = bench(dev, lambda: triatt_sdpa_tail.sdpa_tail(
                q_t, k_t, v_t, b_t, g_t, m.o_weight, x, t_zt, m.scale ** -1,
                rows=None, out_t=True, ckc=(ttnn.MathFidelity.LoFi, True, False, False),
                ending=ending), warm=2, reps=10, inner=4)
            abls = {}
            for abl_name, abl_val in [("no_gate", 4), ("no_wo", 1), ("no_ag", 2), ("no_z", 8), ("no_zt_pkt", 64), ("no_zt_cpy", 128)]:
                triatt_sdpa_tail.TAIL_ABL = abl_val
                abls[abl_name] = bench(dev, lambda: triatt_sdpa_tail.sdpa_tail(
                    q_t, k_t, v_t, b_t, g_t, m.o_weight, x, t_zt, m.scale ** -1,
                    rows=None, out_t=True, ending=ending), warm=1, reps=8, inner=2)["med_us"]
            triatt_sdpa_tail.TAIL_ABL = 0
            ttnn.deallocate(t_zt); ttnn.deallocate(q_t); ttnn.deallocate(k_t); ttnn.deallocate(v_t)
            ttnn.deallocate(g_t); ttnn.deallocate(b_t)
            def run_ln():
                (qq, kk, vv), gg, bb = triatt_ln.ln_qkvgb_heads(
                    x, m.layer_norm_weight, m.layer_norm_bias, m.qkvgb_weight,
                    T._mm_generic.ckc_args(m.compute_kernel_config), H, DH, H, grid,
                    pitch=False, bias_heads=True, l1_outs="qgb")
                ttnn.deallocate(qq); ttnn.deallocate(kk); ttnn.deallocate(vv); ttnn.deallocate(gg); ttnn.deallocate(bb)
            r_ln = bench(dev, run_ln, warm=2, reps=10, inner=2)
            print(json.dumps(dict(op=f"triatt_stages_{tag}", ln=r_ln, sdpa=r_sdpa, sdpa_lofi=r_sdpa_lofi, abls=abls)), flush=True)
        ttnn.deallocate(x)

if __name__ == "__main__":
    main()
