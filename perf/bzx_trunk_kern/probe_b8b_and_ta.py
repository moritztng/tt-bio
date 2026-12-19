"""Probe bmm_res bfp8_b (ns=1 L1-out & res_a) + float64 parity + triatt_sdpa_tail 27-group knobs."""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, trimul_tail, bmm_res, triatt_ln, triatt_sdpa_tail, triatt_qkv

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

def bench(dev, fn, warm=3, reps=12, inner=4):
    for _ in range(warm):
        r = fn()
        assert r is not None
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
                clk_med=int(statistics.median(cs)), clk_min=min(cs))

def main():
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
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
        tm_out.mask01 = True; tm_in.mask01 = True
        ta_st  = T.TriangleAttention(DH, H, False, mk_ta_w(), cfg)
        ta_en  = T.TriangleAttention(DH, H, True,  mk_ta_w(), cfg)

        # 1. bmm_res bfp8_b screen + float64 accuracy
        z = ttnn.clone(base)
        for tag, m, defer_a, defer_b in [("out", tm_out, False, True), ("in", tm_in, True, False)]:
            m(z, mask, add_to_input=True); ttnn.synchronize_device(dev)
            wts = m._t1_w[(False, 0)]
            ckc_t = T._mm_generic.ckc_args(m.compute_kernel_config)
            a, b, g_out = trimul_tail.fused_in_ln(
                z, m.in_norm_weight, m.in_norm_bias, *wts[:2], wts[2] or m.g_out_weight,
                ckc_t, grid, mask=mask)
            ttnn.synchronize_device(dev)
            b_b8 = ttnn.typecast(b, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            a_b8 = ttnn.typecast(a, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ckc_b = T._trimul_bres_ckc(m.compute_kernel_config)
            out_l1_share = T._l1_bank_share(a.shape, 1) // 1024 * 1088
            live_free = triatt_qkv._free_l1(dev) - out_l1_share
            sp, dep, ad, ag, bud = ((2, 1, 2, 4, min(580 * 1024, live_free)) if defer_a
                                    else (2, 2, 1, 0, min(602000, live_free)))

            def run_sp(bb_t, split_v, dep_v, ad_v, ag_v, ts_v=4, mc=ttnn.L1_MEMORY_CONFIG):
                xx = bmm_res.matmul(
                    a, bb_t, compute_kernel_config=ckc_b,
                    transpose_a=defer_a, transpose_b=defer_b, split=split_v, budget=live_free, depth=dep_v,
                    tail_split=ts_v, a_depth=ad_v, ta_ag=ag_v,
                    out_dtype=ttnn.bfloat8_b, out_memory_config=mc)
                assert xx is not None
                ttnn.deallocate(xx)
                return True

            def run_ra(bb_t, dep_v=2, mc=ttnn.DRAM_MEMORY_CONFIG):
                xx = bmm_res.matmul(
                    a, bb_t, compute_kernel_config=ckc_b,
                    transpose_a=defer_a, transpose_b=defer_b, budget=triatt_qkv._free_l1(dev), depth=dep_v,
                    tail_split=2, tail_n_split=4, l1_rot=True, res_a=True, a_chunk_rows=4,
                    a_pace=0 if defer_a else 4, ag_raw=2 if defer_a else None, b_pace=8 if defer_a else 0,
                    out_dtype=ttnn.bfloat8_b, out_memory_config=mc)
                assert xx is not None
                ttnn.deallocate(xx)
                return True

            # Parity vs float64
            a_f64 = ttnn.to_torch(a).double()
            b_f64 = ttnn.to_torch(b).double()
            ref64 = (a_f64.transpose(-1, -2) if defer_a else a_f64) @ (b_f64.transpose(-1, -2) if defer_b else b_f64)
            def rel_rms(xx):
                t = ttnn.to_torch(xx).double()
                return round(float((t - ref64).pow(2).mean().sqrt() / ref64.pow(2).mean().sqrt()), 6)
            x_bf16 = bmm_res.matmul(a, b, compute_kernel_config=ckc_b, transpose_a=defer_a, transpose_b=defer_b,
                                    split=sp, budget=bud, depth=dep, tail_split=4, a_depth=ad, ta_ag=ag,
                                    out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)
            x_b8b  = bmm_res.matmul(a, b_b8, compute_kernel_config=ckc_b, transpose_a=defer_a, transpose_b=defer_b,
                                    split=1, budget=live_free, depth=1, tail_split=4, a_depth=2, ta_ag=0,
                                    out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)
            x_b8ab = bmm_res.matmul(a_b8, b_b8, compute_kernel_config=ckc_b, transpose_a=defer_a, transpose_b=defer_b,
                                    split=1, budget=live_free, depth=1, tail_split=4, a_depth=2, ta_ag=0,
                                    out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)
            err = dict(bf16=rel_rms(x_bf16), b_bfp8=rel_rms(x_b8b), ab_bfp8=rel_rms(x_b8ab))
            ttnn.deallocate(x_bf16); ttnn.deallocate(x_b8b); ttnn.deallocate(x_b8ab); ttnn.deallocate(a_b8)

            res = dict(
                op=f"bmm_res_{tag}", live_free=live_free, err=err,
                sp2_bf16=bench(dev, lambda: run_sp(b, sp, dep, ad, ag)),
                sp2_bfp8=bench(dev, lambda: run_sp(b_b8, sp, dep, ad, ag)),
                ns1_bfp8_ad2=bench(dev, lambda: run_sp(b_b8, 1, 1, 2, 0)),
                ns1_bfp8_ad1=bench(dev, lambda: run_sp(b_b8, 1, 1, 1, 0)),
                ra_bf16=bench(dev, lambda: run_ra(b, 2)),
                ra_bfp8_d2=bench(dev, lambda: run_ra(b_b8, 2)),
                ra_bfp8_d1=bench(dev, lambda: run_ra(b_b8, 1)),
            )
            print(json.dumps(res), flush=True)
            ttnn.deallocate(a); ttnn.deallocate(b); ttnn.deallocate(b_b8); ttnn.deallocate(g_out)
        ttnn.deallocate(z)

        # 2. TriAtt 27-group knob sweep on real calls
        x = ttnn.clone(base)
        orig_sdpa = triatt_sdpa_tail.sdpa_tail
        for tag in ("start", "end"):
            call_idx = [0]
            def cap_sdpa(q, k, v, msk, g, wo, z_in, z_out, scale, **kw):
                idx = call_idx[0]; call_idx[0] += 1
                if (tag == "start" and idx == 0) or (tag == "end" and idx == 1):
                    out = dict(op=f"triatt_knobs_{tag}")
                    out["base"] = bench(dev, lambda: orig_sdpa(q, k, v, msk, g, wo, z_in, z_out, scale, **kw))
                    for name, attr, vals in [
                        ("qc", "Q_CHUNK_OVERRIDE", (128, 256, 512)),
                        ("ztr", "ZT_R_OVERRIDE", (4, 8, 16)),
                        ("subm", "SUBEXP_MATH_TILES", (4, 5, 6, 7, 8)),
                        ("ztn", "ZT_NCRISC_TILES", (0, 2, 3, 4)),
                    ]:
                        cur = getattr(triatt_sdpa_tail, attr)
                        d = {}
                        for v_try in vals:
                            setattr(triatt_sdpa_tail, attr, v_try)
                            try:
                                r = orig_sdpa(q, k, v, msk, g, wo, z_in, z_out, scale, **kw)
                                d[str(v_try)] = "declined" if r is None else bench(dev, lambda: orig_sdpa(q, k, v, msk, g, wo, z_in, z_out, scale, **kw), warm=2, reps=8, inner=4)["med_us"]
                            except Exception as e:
                                d[str(v_try)] = f"err:{type(e).__name__}"
                        setattr(triatt_sdpa_tail, attr, cur)
                        out[name] = d
                    print(json.dumps(out), flush=True)
                return orig_sdpa(q, k, v, msk, g, wo, z_in, z_out, scale, **kw)
            triatt_sdpa_tail.sdpa_tail = cap_sdpa
            zt = []
            try:
                y = ta_st(x, None, add_to_input=True, zt=zt)
                y = ta_en(y, None, add_to_input=True, zt=zt)
            finally:
                for t in zt:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        ttnn.deallocate(t)
            triatt_sdpa_tail.sdpa_tail = orig_sdpa
        ttnn.deallocate(x)

if __name__ == "__main__":
    main()
