"""Decompose the +235 us cost in trimul_t1_b8b T1."""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, trimul_tail

N, C = 512, 128
def clk_path():
    from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
    nodes = umd_index_to_dev_node()
    idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", "0"))[0]
    return f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"
CLK_P = clk_path()
clk = lambda: int(open(CLK_P).read())

def bench(dev, fn, warm=2, reps=8, inner=2):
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
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    gen = torch.Generator().manual_seed(1234)
    rand = lambda *s: torch.randn(*s, generator=gen)
    z_t = rand(1, N, N, C).bfloat16().float()
    mask_t = torch.ones(1, N, N, dtype=torch.float32)
    mask_t[:, 480:, :] = 0.0; mask_t[:, :, 480:] = 0.0
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    mask = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = {
        "norm_in.weight": (1 + rand(C) / 10).bfloat16().float(), "norm_in.bias": (rand(C) / 10).bfloat16().float(),
        "p_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(), "g_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(),
        "norm_out.weight": (1 + rand(C) / 10).bfloat16().float(), "norm_out.bias": (rand(C) / 10).bfloat16().float(),
        "p_out.weight": (rand(C, C) / C**0.5).bfloat16().float(), "g_out.weight": (rand(C, C) / C**0.5).bfloat16().float(),
    }
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        m = T.TriangleMultiplication(False, w, cfg); m.mask01 = True
        z0 = ttnn.clone(base); m(z0, mask, add_to_input=True); ttnn.synchronize_device(dev); ttnn.deallocate(z0)
        wts = m._t1_w[(False, 0)]
        ckc_t = T._mm_generic.ckc_args(m.compute_kernel_config)

        # Build directly via _build_t1 to isolate each factor
        a_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        b_16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        b_8  = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        g_16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

        configs = [
            # name, il, nb, b8b, opts=(lnb, rr, dl1a, qo, dbl, wfl, nostall, zil, ho, gwr, fgd, zpre)
            ("ship_hrr_bf16",      8, 4, False, (True, True,  False, 4, True, 1, True, 0, True,  True,  2, 2)),
            ("qord1_nodl1a_bf16",  8, 4, False, (True, True,  False, 1, True, 1, True, 0, True,  True,  2, 2)),
            ("qord1_dl1a_bf16",    8, 4, False, (True, True,  True,  1, True, 1, True, 0, True,  False, 2, 2)),
            ("il16_qord1_bf16_n4",16, 4, False, (True, True,  False, 1, True, 1, True, 0, True,  True,  2, 2)),
            ("il16_b8b_nodl1a_n4",16, 4, True,  (True, True,  False, 1, True, 1, True, 0, True,  True,  2, 2)),
            ("il16_b8b_nb4",      16, 4, True,  (True, True,  False, 1, True, 1, True, 0, True,  True,  2, 2)),
            ("il16_b8b_dl1a",     16, 8, True,  (True, True,  True,  1, True, 1, True, 0, True,  False, 2, 2)),
            ("il8_b8b_nodl1a",     8, 4, True,  (True, False, False, 1, True, 1, True, 0, False, True,  2, 2)),
        ]
        for name, il, nb, b8b, opts in configs:
            outs = [a_l1, b_8 if b8b else b_16, g_16]
            entry = trimul_tail._build_t1(
                base, m.in_norm_weight, m.in_norm_bias, *wts[:2], wts[2] or m.g_out_weight,
                outs, grid, ckc_t, mask, 1e-5, il, nb, b8=False, group=0, ln1=0, xn=None,
                split=True, mcast=True, fg=False, pair=False, launch=None, stats=None, gm=False,
                opts=opts, b8b=b8b)
            rd, wr, _ = entry["kernels"]
            rd.common_runtime_args = [base.buffer_address(), wts[0].buffer_address(), wts[1].buffer_address(),
                                      (wts[2] or m.g_out_weight).buffer_address(), m.in_norm_weight.buffer_address(),
                                      m.in_norm_bias.buffer_address(), mask.buffer_address(),
                                      outs[0].buffer_address(), outs[1].buffer_address()] + entry["mc"]
            wr.common_runtime_args = [o.buffer_address() for o in outs]
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            inps = [base, wts[0], wts[1], wts[2] or m.g_out_weight, m.in_norm_weight, m.in_norm_bias, mask] + outs
            try:
                r = bench(dev, lambda: ttnn.generic_op(inps, pd))
            except Exception as e:
                r = dict(err=str(e)[:80])
            print(json.dumps(dict(name=name, **r)), flush=True)
        for t in (a_l1, b_16, b_8, g_16): ttnn.deallocate(t)

if __name__ == "__main__":
    main()
