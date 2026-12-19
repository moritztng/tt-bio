"""Probe 1: T2 stage ablations (DRAM vs compute bound?). Probe 2: TriAtt H=4 core_groups 25->27 bit-exact + speed."""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, trimul_tail, bmm_res, permute_back_pk, triatt_sdpa_tail, triatt_qkv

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
    mask_t[:, 480:, :] = 0.0; mask_t[:, :, 480:] = 0.0
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    mask = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def mk_tm_w():
        return {
            "norm_in.weight": (1 + rand(C) / 10).bfloat16().float(), "norm_in.bias": (rand(C) / 10).bfloat16().float(),
            "p_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(), "g_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(),
            "norm_out.weight": (1 + rand(C) / 10).bfloat16().float(), "norm_out.bias": (rand(C) / 10).bfloat16().float(),
            "p_out.weight": (rand(C, C) / C**0.5).bfloat16().float(), "g_out.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }

    def mk_ta_w():
        w = {
            "layer_norm.weight": (1 + rand(C) / 10).bfloat16().float(), "layer_norm.bias": (rand(C) / 10).bfloat16().float(),
            "linear.weight": (rand(H, C) / C**0.5).bfloat16().float(), "linear_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "linear_g.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }
        for k in ("linear_q.weight", "linear_k.weight", "linear_v.weight"):
            w[k] = (rand(C, C) / C**0.5).bfloat16().float()
        return w

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))

        # --- PART 1: T2 ABLATIONS ---
        tm = T.TriangleMultiplication(False, mk_tm_w(), cfg)
        tm.mask01 = True
        z = ttnn.clone(base)
        y_l1 = ttnn.from_torch(rand(1, N, N, C).bfloat16().float(), layout=ttnn.TILE_LAYOUT,
                               dtype=ttnn.bfloat8_b, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        g_out = ttnn.from_torch(rand(1, N, N, C).bfloat16().float(), layout=ttnn.TILE_LAYOUT,
                                dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ckc_t = T._mm_generic.ckc_args(tm.compute_kernel_config)
        t2_abls = {}
        for name, bit in [("base", 0), ("no_ln", 1), ("no_mm", 2), ("no_epil", 8), ("no_sig", 16), ("no_wr", 32), ("no_rd", 64)]:
            trimul_tail.T2_ABL = bit
            t2_abls[name] = bench(dev, lambda: trimul_tail.fused_tail_ln(
                y_l1, tm.out_norm_weight, tm.out_norm_bias, tm.out_p_weight, g_out, z, ckc_t, grid),
                warm=2, reps=10, inner=4)
        trimul_tail.T2_ABL = 0
        print(json.dumps(dict(op="t2_abls", abls=t2_abls)), flush=True)
        ttnn.deallocate(y_l1); ttnn.deallocate(g_out); ttnn.deallocate(z)

        # --- PART 2: TriAtt H=4 core_groups 25 vs 27 (bit-exact + speed) ---
        ta_st = T.TriangleAttention(DH, H, False, mk_ta_w(), cfg)
        ta_en = T.TriangleAttention(DH, H, True,  mk_ta_w(), cfg)
        orig_cg = triatt_sdpa_tail.core_groups

        def new_cg(g, H_arg=16):
            res = orig_cg(g, H_arg)
            gx, gy = g
            if H_arg == 4 and gx >= 3 and gx % 2 == 1 and gy >= 4:
                res = list(res) + [
                    [(gx - 1, 4 * ry + r * 2 + lane) for r in range(2) for lane in range(2)]
                    for ry in range(gy // 4)
                ]
            return res

        # Bit-exact check on start + end pair
        def run_pair_once(cg_fn):
            triatt_sdpa_tail.core_groups = cg_fn
            triatt_sdpa_tail._CACHE.clear()
            xc = ttnn.clone(base)
            zt = []
            try:
                y = ta_st(xc, None, add_to_input=True, zt=zt)
                y = ta_en(y, None, add_to_input=True, zt=zt)
                ttnn.synchronize_device(dev)
                out = ttnn.to_torch(y).clone()
            finally:
                for t in zt:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated(): ttnn.deallocate(t)
                ttnn.deallocate(xc)
            return out

        ref_t = run_pair_once(orig_cg)
        new_t = run_pair_once(new_cg)
        bit_exact = bool(torch.equal(ref_t.view(torch.int16), new_t.view(torch.int16)))
        max_diff = float((ref_t.float() - new_t.float()).abs().max())
        print(json.dumps(dict(op="triatt_cg27_parity", bit_exact=bit_exact, max_diff=max_diff,
                              n_groups_old=len(orig_cg(grid, 4)), n_groups_new=len(new_cg(grid, 4)))), flush=True)

        # Speed A/B on full TriAtt pair AND individual sdpa_tail (start & end)
        x = ttnn.clone(base)
        def bench_pair(cg_fn):
            triatt_sdpa_tail.core_groups = cg_fn
            triatt_sdpa_tail._CACHE.clear()
            def call():
                zt = []
                try:
                    y = ta_st(x, None, add_to_input=True, zt=zt)
                    y = ta_en(y, None, add_to_input=True, zt=zt)
                finally:
                    for t in zt:
                        if isinstance(t, ttnn.Tensor) and t.is_allocated(): ttnn.deallocate(t)
                return y
            return bench(dev, call, warm=3, reps=12, inner=4)

        r_old_1 = bench_pair(orig_cg)
        r_new_1 = bench_pair(new_cg)
        r_new_2 = bench_pair(new_cg)
        r_old_2 = bench_pair(orig_cg)
        triatt_sdpa_tail.core_groups = orig_cg
        print(json.dumps(dict(op="triatt_cg27_abba", old1=r_old_1, new1=r_new_1, new2=r_new_2, old2=r_old_2)), flush=True)
        ttnn.deallocate(x)

if __name__ == "__main__":
    main()
