"""Stage breakdown of trimul_t1_b8b + bmm_res plan sweep on 11x10 card 2."""
import json, os, statistics, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, trimul_tail, bmm_res

N, C = 512, 128
from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
CLK_P = f"/sys/class/tenstorrent/tenstorrent!{umd_index_to_dev_node()[visible_device_indices(os.environ.get('TT_VISIBLE_DEVICES', '0'))[0]]}/tt_aiclk"
clk = lambda: int(open(CLK_P).read())

def bench(dev, fn, warm=2, reps=8, inner=4):
    for _ in range(warm): fn()
    ttnn.synchronize_device(dev)
    ts, cs = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner): fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        cs.append(clk()); ts.append((t1 - t0) * 1e6 / inner)
    return dict(med=round(statistics.median(ts), 1), min=round(min(ts), 1), clk=int(statistics.median(cs)))

def main():
    dev = T.get_device(); grid = tuple(T.COMPUTE_GRID_MAIN)
    gen = torch.Generator().manual_seed(1234); rand = lambda *s: torch.randn(*s, generator=gen)
    base = ttnn.from_torch(rand(1, N, N, C).bfloat16().float(), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m_t = torch.ones(1, N, N); m_t[:, 480:, :] = 0; m_t[:, :, 480:] = 0
    mask = ttnn.from_torch(m_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = {k: ((1 + rand(C)/10) if "norm" in k and "weight" in k else (rand(C)/10) if "norm" in k else (rand(2*C if "in.w" in k else C, C)/C**0.5)).bfloat16().float()
         for k in ("norm_in.weight","norm_in.bias","p_in.weight","g_in.weight","norm_out.weight","norm_out.bias","p_out.weight","g_out.weight")}
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        m = T.TriangleMultiplication(False, w, cfg); m.mask01 = True
        z0 = ttnn.clone(base); m(z0, mask, add_to_input=True); ttnn.synchronize_device(dev); ttnn.deallocate(z0)
        wts = m._t1_w[(False, 0)]; ckc_t = T._mm_generic.ckc_args(m.compute_kernel_config)
        bckc = T._trimul_bres_ckc(m.compute_kernel_config)

        # 1. T1 timings for base (0), il8 (8), il16 (16)
        for tag, val in [("t1_base", 0), ("t1_b8b_il8", 8), ("t1_b8b_il16", 16)]:
            def run_t1(v=val):
                trimul_tail.T1_B8_B = v
                a, b, g = trimul_tail.fused_in_ln(base, m.in_norm_weight, m.in_norm_bias, *wts[:2], wts[2] or m.g_out_weight, ckc_t, grid, mask=mask)
                ttnn.deallocate(a); ttnn.deallocate(b); ttnn.deallocate(g)
            print(json.dumps(dict(stage=tag, **bench(dev, run_t1))), flush=True)
        trimul_tail.T1_B8_B = 0

        # 2. bmm_res plans with a in L1 bf16, x_out in L1 bfp8_b
        a_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        b_16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        b_8  = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        out_l1_share = T._l1_bank_share(a_l1.shape, 1) // 1024 * 1088
        live_free = T._triatt_qkv._free_l1(dev) - out_l1_share
        print(json.dumps(dict(info="live_free_with_x_l1", live_free=live_free, free_l1=T._triatt_qkv._free_l1(dev), out_l1_share=out_l1_share)), flush=True)

        # Outgoing (ta=False, tb=True) and Incoming (ta=True, tb=False)
        for mode, ta, tb in [("out", False, True), ("in", True, False)]:
            plans = [
                ("bf16_base", b_16, 2, 1 if ta else 2, 2 if ta else 1, 4 if ta else 0, min(580*1024 if ta else 602000, live_free), False),
                ("b8b_ns1_d1_ad1", b_8, 1, 1, 1, 4 if ta else 0, live_free, False),
                ("b8b_ns1_d1_ad2", b_8, 1, 1, 2, 4 if ta else 0, live_free, False),
                ("b8b_ns2_d2_ad1", b_8, 2, 2, 1, 4 if ta else 0, live_free, False),
                ("b8b_ns2_d2_ad2", b_8, 2, 2, 2, 4 if ta else 0, live_free, False),
                ("b8b_ns2_d1_ad2", b_8, 2, 1, 2, 4 if ta else 0, live_free, False),
            ]
            for name, bt, sp, dep, ad, ag, bud, ra in plans:
                def run_b(bt=bt, sp=sp, dep=dep, ad=ad, ag=ag, bud=bud, ra=ra):
                    x = bmm_res.matmul(a_l1, bt, compute_kernel_config=bckc, transpose_a=ta, transpose_b=tb,
                                       split=sp, budget=bud, depth=dep, tail_split=4, a_depth=ad, ta_ag=ag,
                                       out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                    if x is None: raise RuntimeError("declined")
                    ttnn.deallocate(x)
                try:
                    r = bench(dev, run_b)
                except Exception as e:
                    r = dict(err=str(e)[:90])
                print(json.dumps(dict(stage=f"bmm_{mode}_{name}", **r)), flush=True)

            # Also check res_a (simulates p150a 13x10 where res_a fits L1, using DRAM out_mc so 11x10 fits too)
            for name, bt in [("bf16_resa_dramout", b_16), ("b8b_resa_dramout", b_8)]:
                def run_ra(bt=bt):
                    x = bmm_res.matmul(a_l1, bt, compute_kernel_config=bckc, transpose_a=ta, transpose_b=tb,
                                       budget=T._triatt_qkv._free_l1(dev), depth=2, tail_split=2, tail_n_split=4,
                                       l1_rot=True, res_a=True, a_chunk_rows=4, a_pace=0 if ta else 4,
                                       ag_raw=2 if ta else None, b_pace=8 if ta else 0,
                                       out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    if x is None: raise RuntimeError("declined")
                    ttnn.deallocate(x)
                try:
                    r = bench(dev, run_ra)
                except Exception as e:
                    r = dict(err=str(e)[:90])
                print(json.dumps(dict(stage=f"bmm_{mode}_{name}", **r)), flush=True)

        for t in (a_l1, b_16, b_8): ttnn.deallocate(t)

if __name__ == "__main__":
    main()
