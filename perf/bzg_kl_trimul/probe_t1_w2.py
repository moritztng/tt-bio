#!/usr/bin/env python3
"""Wave 2 T1 (trimul_in_t1) batched/fused LN + G_FIRST + IL=4/8/16 (rr/norr, 12x10/12x9) probe on .33."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]
from perf.bzg_kl_trimul.roofline_probe import clk, run_interleaved

N, C = 512, 128


def main():
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, tenstorrent as T, trimul_tail as TT
    from perf.bzg_astra import placement as PL

    dev = T.get_device()
    weights, z_t, mask_t = PL.fixture(torch)
    base = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m = ttnn.from_torch(mask_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mod = T.TriangleMultiplication(False, weights, cfg)
        ckc = T._mm_generic.ckc_args(cfg)
        wpT_t, wgT_t, _ = TT.t1_host_weights(
            mod._g_in_t.detach(), mod._p_in_t.detach(), mod.weights["g_out.weight"].detach().t())
        up = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
        wpT, wgT, wgo = up(wpT_t), up(wgT_t), mod.g_out_weight

        # Float64 exact reference for a, b, g_out
        z64 = z_t.double()
        mean = z64.mean(-1, keepdim=True)
        var = ((z64 - mean) ** 2).mean(-1, keepdim=True)
        xn64 = (z64 - mean) * torch.rsqrt(var + 1e-5) * weights["in_norm.weight"].double() + weights["in_norm.bias"].double()
        p64 = xn64 @ mod._p_in_t.detach().double().t()
        g64 = torch.sigmoid(xn64 @ mod._g_in_t.detach().double().t())
        a64 = (p64[..., :C] * g64[..., :C] * mask_t.double().unsqueeze(-1)).permute(0, 3, 1, 2)
        b64 = (p64[..., C:] * g64[..., C:]).permute(0, 3, 1, 2)
        go64 = xn64 @ mod.weights["g_out.weight"].detach().double().t()
        refs64 = [a64, b64, go64]

        def call_t1(cfg_d):
            il = cfg_d["il"]
            nb = cfg_d["nb"]
            grid = tuple(cfg_d.get("grid", T.COMPUTE_GRID_MAIN))
            TT.T1_ABL = cfg_d.get("abl", 0)
            TT.T1_WFL = cfg_d.get("wfl", 0)
            TT.T1_ZPRE = cfg_d.get("zpre", 2)
            TT.T1_ZIL = 0
            TT.T1_LN_BLK = 1
            TT.T1_PSIG_FIRST = True
            TT.T1_PSIG_NOSTALL = cfg_d.get("nostall", True)
            TT.T1_DBL_OUT = cfg_d.get("dbl", False)
            TT.T1_RR = cfg_d.get("rr", False)
            TT.T1_Q_ORDER = cfg_d.get("qord", 1)
            TT.T1_DIRECT_L1_A = cfg_d.get("dl1a", True)
            TT.T1_CPU_GATH = 0
            TT.T1_LN_BATCH = cfg_d.get("lnb", False)
            TT.T1_LN_FUSED = cfg_d.get("lnf", False)
            TT.T1_G_FIRST = cfg_d.get("gf", 0)
            TT.T1_L1_OUTPUT = "a"
            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            key = ("probe_t1_w2", tuple(sorted(cfg_d.items())))
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo, outs, grid, ckc, m, 1e-5,
                    il, nb, False, 0, 0, None, True, True, False, False, (0, 8, 0, 4), None, False)
            reader, writer, _ = entry["kernels"]
            reader.common_runtime_args = [
                base.buffer_address(), wpT.buffer_address(), wgT.buffer_address(), wgo.buffer_address(),
                mod.in_norm_weight.buffer_address(), mod.in_norm_bias.buffer_address(), m.buffer_address(),
                oa.buffer_address(), ob.buffer_address()
            ] + entry["mc"]
            writer.common_runtime_args = [o.buffer_address() for o in outs]
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            ttnn.generic_op([base, wpT, wgT, wgo, mod.in_norm_weight, mod.in_norm_bias, m] + outs, pd)
            return oa, ob, og

        arms = [
            ("plain_il4",            dict(il=4,  nb=32, nostall=False, dl1a=False, qord=0)),
            ("il4_dl1a_q1",          dict(il=4,  nb=32, dl1a=True, qord=1)),
            ("il4_lnb",              dict(il=4,  nb=16, lnb=True)),
            ("il4_lnb_gf1",          dict(il=4,  nb=16, lnb=True, gf=1)),
            ("il4_lnb_gf2",          dict(il=4,  nb=16, lnb=True, gf=2)),
            ("il4_lnf",              dict(il=4,  nb=16, lnb=True, lnf=True)),
            ("il4_lnf_gf1",          dict(il=4,  nb=16, lnb=True, lnf=True, gf=1)),
            ("il4_lnf_gf2",          dict(il=4,  nb=16, lnb=True, lnf=True, gf=2)),
            ("il4_lnf_gf2_dbl",      dict(il=4,  nb=16, lnb=True, lnf=True, gf=2, dbl=True)),
            ("il8_norr_lnb",         dict(il=8,  nb=16, rr=False, wfl=1, lnb=True)),
            ("il8_norr_lnf_gf1",     dict(il=8,  nb=16, rr=False, wfl=1, lnb=True, lnf=True, gf=1)),
            ("il8_rr_lnf_gf1",       dict(il=8,  nb=16, rr=True,  wfl=1, lnb=True, lnf=True, gf=1)),
            ("il16_norr_lnb",        dict(il=16, nb=8,  rr=False, wfl=1, lnb=True)),
            ("il16_norr_lnf",        dict(il=16, nb=8,  rr=False, wfl=1, lnb=True, lnf=True)),
            ("il16_rr_lnf",          dict(il=16, nb=8,  rr=True,  wfl=1, lnb=True, lnf=True)),
            ("il16_norr_lnf_12x9",   dict(il=16, nb=8,  rr=False, wfl=1, lnb=True, lnf=True, grid=(12, 9))),
            ("il16_rr_lnf_12x9",     dict(il=16, nb=8,  rr=True,  wfl=1, lnb=True, lnf=True, grid=(12, 9))),
            # Compute-only & DM-only diagnostics
            ("cmp_plain_il4",        dict(il=4,  nb=32, nostall=False, dl1a=False, qord=0, abl=112)),
            ("cmp_il4_lnb_gf2",      dict(il=4,  nb=16, lnb=True, gf=2, abl=112)),
            ("cmp_il4_lnf_gf2",      dict(il=4,  nb=16, lnb=True, lnf=True, gf=2, abl=112)),
            ("cmp_il16_lnf",         dict(il=16, nb=8,  lnb=True, lnf=True, abl=112)),
            ("dm_il16_norr",         dict(il=16, nb=8,  rr=False, wfl=1, lnb=True, abl=15)),
            ("dm_il16_rr",           dict(il=16, nb=8,  rr=True,  wfl=1, lnb=True, abl=15)),
            ("dm_il16_norr_12x9",    dict(il=16, nb=8,  rr=False, wfl=1, lnb=True, grid=(12, 9), abl=15)),
        ]

        ref = None
        valid_arms = []
        acc_info = {}
        for name, cfg_d in arms:
            try:
                oa, ob, og = call_t1(cfg_d)
                ttnn.synchronize_device(dev)
                if cfg_d.get("abl", 0) == 0:
                    outs = [ttnn.to_torch(t).clone() for t in (oa, ob, og)]
                    if ref is None:
                        ref = outs
                    eq = [bool(torch.equal(x, y)) for x, y in zip(outs, ref)]
                    md = [round(float((x.float() - y.float()).abs().max().item()), 6) for x, y in zip(outs, ref)]
                    r64 = [round(float(((x.double() - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()), 6)
                           for x, r in zip(outs, refs64)]
                    acc_info[name] = dict(eq=eq, maxd=md, rel64=r64)
                    print(f"[CHECK] {name:20s} eq={eq} maxd={md} rel64={r64}", flush=True)
                for t in (oa, ob, og):
                    ttnn.deallocate(t)
                valid_arms.append((name, cfg_d))
            except Exception as e:
                print(f"[SKIP ] {name:20s} ERROR: {e}", flush=True)

        calls = 10
        def run_one(spec):
            _, cfg_d = spec
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(calls):
                oa, ob, og = call_t1(cfg_d)
                if i == calls // 2:
                    clock = clk()
                for t in (oa, ob, og):
                    ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
            return (time.perf_counter_ns() - t0) / (1e6 * calls), clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, valid_arms, run_one, reps=5, calls=calls)
        for name, row in res.items():
            extra = acc_info.get(name, {})
            print(f"[TIME ] {name:20s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {extra}", flush=True)
        print(json.dumps({"event": "t1_w2", "res": res, "acc": acc_info}), flush=True)


if __name__ == "__main__":
    main()
