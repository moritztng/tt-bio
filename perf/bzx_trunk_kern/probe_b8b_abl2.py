"""Pinpoint the remaining +44 us in b8b_il16_nb16_dl1a vs ship_hrr_bf16."""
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
from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
CLK_P = f"/sys/class/tenstorrent/tenstorrent!{umd_index_to_dev_node()[visible_device_indices(os.environ.get('TT_VISIBLE_DEVICES', '0'))[0]]}/tt_aiclk"
clk = lambda: int(open(CLK_P).read())

def bench(dev, fn):
    for _ in range(2): fn()
    ttnn.synchronize_device(dev)
    ts, cs = [], []
    for _ in range(6):
        t0 = time.perf_counter()
        for _ in range(2): fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        cs.append(clk()); ts.append((t1 - t0) * 1e6 / 2)
    return dict(med=round(statistics.median(ts), 1), clk=int(statistics.median(cs)))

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
    a_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    b_16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    b_8  = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    g_16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    for name, il, nb, b8b, opts in [
        ("ship_bf16_q4",     8,  4, False, (True, True, False, 4, True, 1, True, 0, True, True, 2, 2)),
        ("b8b_il16_nb16_q1",16, 16, True,  (True, True, True,  1, True, 1, True, 0, True, True, 2, 2)),
        ("b8b_il16_nb16_fg1",16,16, True,  (True, True, True,  1, True, 1, True, 0, True, True, 1, 2)),
        ("b8b_il16_nb16_zp0",16,16, True,  (True, True, True,  1, True, 1, True, 0, True, True, 2, 0)),
    ]:
        row = {"name": name}
        outs = [a_l1, b_8 if b8b else b_16, g_16]
        for abl in (0, 32, 64, 96):
            trimul_tail.T1_ABL = abl
            entry = trimul_tail._build_t1(base, m.in_norm_weight, m.in_norm_bias, *wts[:2], wts[2] or m.g_out_weight,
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
            row[f"abl{abl}"] = bench(dev, lambda: ttnn.generic_op(inps, pd))
        trimul_tail.T1_ABL = 0
        print(json.dumps(row), flush=True)
    for t in (a_l1, b_16, b_8, g_16): ttnn.deallocate(t)
