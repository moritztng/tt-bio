"""Bit-exact parity + 1350 MHz ABBA op_probe for T2_PK (T2 reading L1 bfp8 x_chunk directly)."""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T, boltz2, trimul_tail, permute_back_pk

N, C = 512, 128

def clk_path():
    from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
    nodes = umd_index_to_dev_node()
    idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", "0"))[0]
    return f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"

CLK_P = clk_path()
def clk():
    with open(CLK_P) as f: return int(f.read())

def bench(dev, fn, warm=3, reps=12, inner=4):
    for _ in range(warm):
        r = fn(); assert r is not None
    ttnn.synchronize_device(dev)
    ts, cs = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner): fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        cs.append(clk()); ts.append((t1 - t0) * 1e6 / inner)
    return dict(med_us=round(statistics.median(ts), 1), min_us=round(min(ts), 1),
                clk_med=int(statistics.median(cs)), clk_min=min(cs))

def main():
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    gen = torch.Generator().manual_seed(42)
    rand = lambda *s: torch.randn(*s, generator=gen)
    x_t = rand(1, C, N, N).bfloat16().float()
    g_t = rand(1, N, N, C).bfloat16().float()
    z_t = rand(1, N, N, C).bfloat16().float()
    w = {
        "norm_in.weight": (1 + rand(C) / 10).bfloat16().float(), "norm_in.bias": (rand(C) / 10).bfloat16().float(),
        "p_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(), "g_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(),
        "norm_out.weight": (1 + rand(C) / 10).bfloat16().float(), "norm_out.bias": (rand(C) / 10).bfloat16().float(),
        "p_out.weight": (rand(C, C) / C**0.5).bfloat16().float(), "g_out.weight": (rand(C, C) / C**0.5).bfloat16().float(),
    }
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        tm = T.TriangleMultiplication(False, w, cfg)
        ckc_t = T._mm_generic.ckc_args(tm.compute_kernel_config)

        x_l1 = ttnn.from_torch(x_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        g_out = ttnn.from_torch(g_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        # Reference: permute_back_pk(x_l1 -> y_l1[bfp8_b]) + fused_tail_ln(y_l1)
        z_ref = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        permute_back_pk.permute_back_pk(x_l1, y_l1, grid, 0)
        trimul_tail.fused_tail_ln(y_l1, tm.out_norm_weight, tm.out_norm_bias, tm.out_p_weight, g_out, z_ref, ckc_t, grid)
        ttnn.synchronize_device(dev)
        ref_torch = ttnn.to_torch(z_ref).clone()
        ttnn.deallocate(y_l1); ttnn.deallocate(z_ref)

        # Test T2_PK for pk_rows in (16, 32) and out_dtype in (bfp8_b, bfloat16)
        for pk_rows in (16, 32):
            for dt_name, dt in [("bfp8", ttnn.bfloat8_b), ("bf16", ttnn.bfloat16)]:
                z_pk = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                r = trimul_tail.fused_tail_ln_pk(x_l1, tm.out_norm_weight, tm.out_norm_bias, tm.out_p_weight, g_out, z_pk, ckc_t, grid, out_dtype=dt, pk_rows=pk_rows)
                assert r is not None
                ttnn.synchronize_device(dev)
                pk_torch = ttnn.to_torch(z_pk).clone()
                eq = bool(torch.equal(ref_torch.view(torch.int16), pk_torch.view(torch.int16)))
                md = float((ref_torch.float() - pk_torch.float()).abs().max())
                mean_d = float((ref_torch.float() - pk_torch.float()).abs().mean())
                print(json.dumps(dict(check=f"t2pk_r{pk_rows}_{dt_name}", bit_exact=eq, max_diff=md, mean_diff=mean_d)), flush=True)
                ttnn.deallocate(z_pk)

        # ABBA speed: (permute_back_pk + T2) vs T2_PK(r16, bfp8) vs T2_PK(r32, bfp8)
        z_run = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        def run_old():
            yl = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
            permute_back_pk.permute_back_pk(x_l1, yl, grid, 0)
            res = trimul_tail.fused_tail_ln(yl, tm.out_norm_weight, tm.out_norm_bias, tm.out_p_weight, g_out, z_run, ckc_t, grid)
            ttnn.deallocate(yl)
            return res
        def run_pk16():
            return trimul_tail.fused_tail_ln_pk(x_l1, tm.out_norm_weight, tm.out_norm_bias, tm.out_p_weight, g_out, z_run, ckc_t, grid, out_dtype=ttnn.bfloat8_b, pk_rows=16)
        def run_pk32():
            return trimul_tail.fused_tail_ln_pk(x_l1, tm.out_norm_weight, tm.out_norm_bias, tm.out_p_weight, g_out, z_run, ckc_t, grid, out_dtype=ttnn.bfloat8_b, pk_rows=32)

        o1 = bench(dev, run_old)
        p16_1 = bench(dev, run_pk16)
        p32_1 = bench(dev, run_pk32)
        p16_2 = bench(dev, run_pk16)
        o2 = bench(dev, run_old)
        print(json.dumps(dict(abba=dict(old1=o1, pk16_1=p16_1, pk32_1=p32_1, pk16_2=p16_2, old2=o2))), flush=True)

if __name__ == "__main__":
    main()
