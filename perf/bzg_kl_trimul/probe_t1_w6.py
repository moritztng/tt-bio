#!/usr/bin/env python3
"""Wave 6 T1 probe: NOC credit pacing (ZPACE/APACE/WPACE) + ZIL=1 + g8 + LUT2 mode 1/2."""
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

    dev = T.get_device()
    rng = torch.Generator().manual_seed(42)
    z_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
    lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
    lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()
    wpT_t = (torch.randn((2 * C, C), generator=rng) * 0.1).bfloat16()
    wgT_t = (torch.randn((2 * C, C), generator=rng) * 0.1).bfloat16()
    wgo_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
    mask_t = torch.ones((1, N, N), dtype=torch.bfloat16)

    put = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z, lw, lb = put(z_t), put(lw_t), put(lb_t)
    wpT, wgT, wgo, mask = put(wpT_t), put(wgT_t), put(wgo_t), put(mask_t)

    z64 = z_t.double()
    mean = z64.mean(-1, keepdim=True)
    var = ((z64 - mean) ** 2).mean(-1, keepdim=True)
    xn64 = (z64 - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
    ab64 = (xn64 @ wpT_t.double().T) * torch.sigmoid(xn64 @ wgT_t.double().T)
    refs = (ab64[..., :C].permute(0, 3, 1, 2), ab64[..., C:].permute(0, 3, 1, 2), xn64 @ wgo_t.double())

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)
        default_grid = tuple(T.COMPUTE_GRID_MAIN)

        def run_t1_cfg(cfg_d):
            il = cfg_d["il"]
            nb = cfg_d.get("nb", 8)
            TT.SIGPOLY_OV = cfg_d.get("sig", 3)
            TT.SIGLUT2_MODE = cfg_d.get("lmode", 2)
            TT.T1_RR = cfg_d.get("rr", True)
            TT.T1_LN_BATCH = cfg_d.get("lnb", True)
            TT.T1_DIRECT_L1_A = cfg_d.get("dl1a", True)
            TT.T1_Q_ORDER = cfg_d.get("qord", 1)
            TT.T1_DBL_OUT = cfg_d.get("dbl", True)
            TT.T1_WFL = cfg_d.get("wfl", 1)
            TT.T1_ZPRE = cfg_d.get("zpre", 2)
            TT.T1_ZIL = cfg_d.get("zil", 0)
            TT.T1_ZPACE = cfg_d.get("zpace", 0)
            TT.T1_APACE = cfg_d.get("apace", 0)
            TT.T1_WPACE = cfg_d.get("wpace", 0)
            TT.T1_PIPE_G = False
            TT.T1_PSIG_NOSTALL = cfg_d.get("nostall", True)
            TT.T1_ABL = cfg_d.get("abl", 0)
            TT.T1_L1_OUTPUT = "auto"
            g8 = cfg_d.get("g8", False)
            mcast = cfg_d.get("mcast", True)
            grid = cfg_d.get("grid", default_grid)

            oa = ttnn.empty((1, C, N, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.empty((1, C, N, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.empty((1, N, N, C), dtype=ttnn.bfloat8_b if g8 else ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            key = ("probe_t1_w6", tuple(sorted(cfg_d.items())))
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    z, lw, lb, wpT, wgT, wgo, outs, grid, ckc, mask, 1e-5,
                    il, nb, False, 0, 0, None, True, mcast, False, False, (0, 8, 0, 4), None, False)
            reader, writer, _ = entry["kernels"]
            reader.common_runtime_args = [
                z.buffer_address(), wpT.buffer_address(), wgT.buffer_address(), wgo.buffer_address(),
                lw.buffer_address(), lb.buffer_address(), mask.buffer_address(),
                oa.buffer_address(), ob.buffer_address(),
            ] + entry["mc"]
            writer.common_runtime_args = [o.buffer_address() for o in outs]
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            ttnn.generic_op([z, wpT, wgT, wgo, lw, lb, mask] + outs, pd)
            return oa, ob, og

        arms = [
            ("plain_il4",            dict(il=4,  nb=32, sig=1, rr=False, nostall=False, dl1a=False, qord=0, lnb=False, dbl=False, wfl=0)),
            # Bit-exact V=1 with pacing
            ("v1_il8_base",          dict(il=8,  nb=16, sig=1)),
            ("v1_il8_zil1",          dict(il=8,  nb=16, sig=1, zil=1)),
            ("v1_il8_p_z4_a4_w4",    dict(il=8,  nb=16, sig=1, zil=1, zpace=4, apace=4, wpace=4)),
            ("v1_il8_p_z8_a2_w4",    dict(il=8,  nb=16, sig=1, zil=1, zpace=8, apace=2, wpace=4)),
            # V=3 bf16 g: ZIL=1 + pacing sweep
            ("v3_il16_zil1",         dict(il=16, nb=8,  sig=3, zil=1)),
            ("v3_il16_zil1_z4",      dict(il=16, nb=8,  sig=3, zil=1, zpace=4)),
            ("v3_il16_zil1_a4",      dict(il=16, nb=8,  sig=3, zil=1, apace=4)),
            ("v3_il16_zil1_a2",      dict(il=16, nb=8,  sig=3, zil=1, apace=2)),
            ("v3_il16_zil1_a1",      dict(il=16, nb=8,  sig=3, zil=1, apace=1)),
            ("v3_il16_zil1_w4",      dict(il=16, nb=8,  sig=3, zil=1, wpace=4)),
            ("v3_il16_zil1_z4a2w4",  dict(il=16, nb=8,  sig=3, zil=1, zpace=4, apace=2, wpace=4)),
            ("v3_il16_zil1_z4a4w4",  dict(il=16, nb=8,  sig=3, zil=1, zpace=4, apace=4, wpace=4)),
            ("v3_il8_zil1",          dict(il=8,  nb=16, sig=3, zil=1)),
            ("v3_il8_zil1_z4a4w4",   dict(il=8,  nb=16, sig=3, zil=1, zpace=4, apace=4, wpace=4)),
            ("v3_il8_zil1_z4a2w4",   dict(il=8,  nb=16, sig=3, zil=1, zpace=4, apace=2, wpace=4)),
            # V=3 + g8 + ZIL=1 + pacing
            ("v3_il16_zil1_g8",      dict(il=16, nb=8,  sig=3, zil=1, g8=True)),
            ("v3_il16_zil1_g8_p424", dict(il=16, nb=8,  sig=3, zil=1, g8=True, zpace=4, apace=2, wpace=4)),
            ("v3_il16_zil1_g8_p444", dict(il=16, nb=8,  sig=3, zil=1, g8=True, zpace=4, apace=4, wpace=4)),
            ("v3_il8_zil1_g8",       dict(il=8,  nb=16, sig=3, zil=1, g8=True)),
            ("v3_il8_zil1_g8_p444",  dict(il=8,  nb=16, sig=3, zil=1, g8=True, zpace=4, apace=4, wpace=4)),
            ("v3_il8_zil1_g8_p424",  dict(il=8,  nb=16, sig=3, zil=1, g8=True, zpace=4, apace=2, wpace=4)),
            # LUT2 mode 1 accuracy check
            ("v3_m1_il8_zil1",       dict(il=8,  nb=16, sig=3, zil=1, lmode=1)),
            # DM ceilings with pacing
            ("dm_il16_g8_nopace",    dict(il=16, nb=8,  sig=3, zil=1, g8=True, abl=15)),
            ("dm_il16_g8_p424",      dict(il=16, nb=8,  sig=3, zil=1, g8=True, zpace=4, apace=2, wpace=4, abl=15)),
            ("dm_il16_bf16_p424",    dict(il=16, nb=8,  sig=3, zil=1, g8=False, zpace=4, apace=2, wpace=4, abl=15)),
        ]

        plain_outs = None
        valid_arms = []
        acc_info = {}
        for name, cfg_d in arms:
            try:
                outs = run_t1_cfg(cfg_d)
                ttnn.synchronize_device(dev)
                if cfg_d.get("abl", 0) == 0:
                    ts = [ttnn.to_torch(o).clone() for o in outs]
                    if plain_outs is None:
                        plain_outs = ts
                    eq = [bool(torch.equal(t, p)) for t, p in zip(ts, plain_outs)]
                    rel64 = [round(float(((t.double() - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()), 6)
                             for t, r in zip(ts, refs)]
                    acc_info[name] = dict(eq=eq, rel64=rel64)
                    print(f"[CHECK] {name:22s} eq={eq} rel64={rel64}", flush=True)
                for o in outs:
                    ttnn.deallocate(o)
                valid_arms.append((name, cfg_d))
            except Exception as e:
                print(f"[SKIP ] {name:22s} ERROR: {e}", flush=True)

        calls = 12
        def run_one(spec):
            _, cfg_d = spec
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(calls):
                outs = run_t1_cfg(cfg_d)
                if i == calls // 2:
                    clock = clk()
                for o in outs:
                    ttnn.deallocate(o)
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * calls)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, valid_arms, run_one, reps=5, calls=calls)
        for name, row in res.items():
            extra = acc_info.get(name, {})
            print(f"[TIME ] {name:22s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {extra}", flush=True)
        print(json.dumps({"event": "t1_w6", "res": res, "acc": acc_info}), flush=True)


if __name__ == "__main__":
    main()
