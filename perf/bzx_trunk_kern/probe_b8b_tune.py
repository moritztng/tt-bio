"""Inspect tm_out/tm_in actual bmm_res plans + T1 b8b knob sweep."""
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

def abba(dev, fn_a, fn_b, pairs=8, inner=4):
    for _ in range(2): fn_a(); fn_b()
    ttnn.synchronize_device(dev)
    da, db, deltas, ca, cb = [], [], [], [], []
    for p in range(pairs):
        order = [("a", fn_a), ("b", fn_b)] if p % 2 == 0 else [("b", fn_b), ("a", fn_a)]
        res = {}
        for k, fn in order:
            t0 = time.perf_counter()
            for _ in range(inner): fn()
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            res[k] = ((t1 - t0) * 1e6 / inner, clk())
        da.append(res["a"][0]); ca.append(res["a"][1])
        db.append(res["b"][0]); cb.append(res["b"][1])
        deltas.append(res["b"][0] - res["a"][0])
    return dict(a_med=round(statistics.median(da), 1), b_med=round(statistics.median(db), 1),
                delta=round(statistics.median(deltas), 1), a_clk=int(statistics.median(ca)), b_clk=int(statistics.median(cb)))

def main():
    dev = T.get_device(); grid = tuple(T.COMPUTE_GRID_MAIN)
    gen = torch.Generator().manual_seed(1234); rand = lambda *s: torch.randn(*s, generator=gen)
    base = ttnn.from_torch(rand(1, N, N, C).bfloat16().float(), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m_t = torch.ones(1, N, N); m_t[:, 480:, :] = 0; m_t[:, :, 480:] = 0
    mask = ttnn.from_torch(m_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    mk_w = lambda: {k: ((1 + rand(C)/10) if "norm" in k and "weight" in k else (rand(C)/10) if "norm" in k else (rand(2*C if "in.w" in k else C, C)/C**0.5)).bfloat16().float()
                    for k in ("norm_in.weight","norm_in.bias","p_in.weight","g_in.weight","norm_out.weight","norm_out.bias","p_out.weight","g_out.weight")}
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        tm_out = T.TriangleMultiplication(False, mk_w(), cfg); tm_out.mask01 = True
        tm_in  = T.TriangleMultiplication(True,  mk_w(), cfg); tm_in.mask01 = True

        # Trace bmm_res cache keys for base vs b8b_il16 on out and in
        for tag, m in [("out", tm_out), ("in", tm_in)]:
            for val in (0, 8, 16):
                bmm_res._CACHE.clear()
                trimul_tail.T1_B8_B = val
                z0 = ttnn.clone(base); m(z0, mask, add_to_input=True); ttnn.synchronize_device(dev); ttnn.deallocate(z0)
                print(json.dumps(dict(trace=f"{tag}_val{val}", bmm_keys=[str(k) for k in bmm_res._CACHE.keys()])), flush=True)
        trimul_tail.T1_B8_B = 0

        # Clean ABBA for out and in with il=16 vs base
        for tag, m in [("out", tm_out), ("in", tm_in)]:
            z_run = ttnn.clone(base)
            def run_m(val, m=m):
                trimul_tail.T1_B8_B = val
                m(z_run, mask, add_to_input=True)
            for il_try in (8, 16):
                r = abba(dev, lambda: run_m(0), lambda v=il_try: run_m(v), pairs=6, inner=4)
                print(json.dumps(dict(op=f"tm_{tag}_il{il_try}", **r)), flush=True)
            ttnn.deallocate(z_run)
        trimul_tail.T1_B8_B = 0

        # T1 standalone sweep comparing base vs b8b knobs
        wts = tm_out._t1_w[(False, 0)]; ckc_t = T._mm_generic.ckc_args(tm_out.compute_kernel_config)
        a_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        b_16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        b_8  = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        g_16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

        def make_t1_fn(il, nb, b8b, opts):
            outs = [a_l1, b_8 if b8b else b_16, g_16]
            entry = trimul_tail._build_t1(base, tm_out.in_norm_weight, tm_out.in_norm_bias, *wts[:2], wts[2] or tm_out.g_out_weight,
                                          outs, grid, ckc_t, mask, 1e-5, il, nb, b8=False, group=0, ln1=0, xn=None,
                                          split=True, mcast=True, fg=False, pair=False, launch=None, stats=None, gm=False,
                                          opts=opts, b8b=b8b)
            rd, wr, _ = entry["kernels"]
            rd.common_runtime_args = [base.buffer_address(), wts[0].buffer_address(), wts[1].buffer_address(),
                                      (wts[2] or tm_out.g_out_weight).buffer_address(), tm_out.in_norm_weight.buffer_address(),
                                      tm_out.in_norm_bias.buffer_address(), mask.buffer_address(),
                                      outs[0].buffer_address(), outs[1].buffer_address()] + entry["mc"]
            wr.common_runtime_args = [o.buffer_address() for o in outs]
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            inps = [base, wts[0], wts[1], wts[2] or tm_out.g_out_weight, tm_out.in_norm_weight, tm_out.in_norm_bias, mask] + outs
            return lambda: ttnn.generic_op(inps, pd)

        fn_base = make_t1_fn(8, 4, False, (True, True, False, 4, True, 1, True, 0, True, True, 2, 2))
        cands = [
            # name, il, nb, opts=(lnb, rr, dl1a, qo, dbl, wfl, nostall, zil, ho, gwr, fgd, zpre)
            ("b8b_il16_nb8_dl1a",   16, 8, (True, True,  True,  1, True, 1, True, 0, True,  True, 2, 2)),
            ("b8b_il16_nb4_dl1a",   16, 4, (True, True,  True,  1, True, 1, True, 0, True,  True, 2, 2)),
            ("b8b_il16_nb4_nodl1a", 16, 4, (True, True,  False, 1, True, 1, True, 0, True,  True, 2, 2)),
            ("b8b_il16_nb8_nodl1a", 16, 8, (True, True,  False, 1, True, 1, True, 0, True,  True, 2, 2)),
            ("b8b_il16_nb16_dl1a",  16, 16,(True, True,  True,  1, True, 1, True, 0, True,  True, 2, 2)),
            ("b8b_il16_nb8_wfl2",   16, 8, (True, True,  True,  1, True, 2, True, 0, True,  True, 2, 2)),
            ("b8b_il16_nb8_noho",   16, 8, (True, True,  True,  1, True, 1, True, 0, False, True, 2, 2)),
            ("b8b_il8_nb4_dl1a",     8, 4, (True, False, True,  1, True, 1, True, 0, False, True, 2, 2)),
        ]
        for name, il, nb, opts in cands:
            try:
                fn = make_t1_fn(il, nb, True, opts)
                r = abba(dev, fn_base, fn, pairs=6, inner=2)
            except Exception as e:
                r = dict(err=str(e)[:80])
            print(json.dumps(dict(t1=name, **r)), flush=True)
        for t in (a_l1, b_16, b_8, g_16): ttnn.deallocate(t)

if __name__ == "__main__":
    main()
