#!/usr/bin/env python3
"""Wave 7 T2 probe: V=1 (poly8) & V=2 (trimul_sig6) x T2_PSIG=0/2 x NOC pacing (ZW=0/1, XPACE=4, GPACE=1/2)."""
from __future__ import annotations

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
    grid = tuple(T.COMPUTE_GRID_MAIN)
    put = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=mc)

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)

        rng = torch.Generator().manual_seed(43)
        y_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
        g_t = (torch.randn((1, N, N, C), generator=rng) * 1.0).bfloat16()
        z_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
        wp_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
        lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
        lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()

        y_l1 = put(y_t, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
        g_dr = put(g_t)
        z_base, wp, lw, lb = put(z_t), put(wp_t), put(lw_t), put(lb_t)
        y_q = ttnn.to_torch(y_l1).double()
        mean = y_q.mean(-1, keepdim=True)
        var = ((y_q - mean) ** 2).mean(-1, keepdim=True)
        xn = (y_q - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
        ref64 = (xn @ wp_t.double()) * torch.sigmoid(g_t.double()) + z_t.double()

        arms = [
            ("plain_v1",              dict(sig=1, lnb=False, zw=True,  psig=0, xp=0, gp=0)),
            ("v1_lnb_zw1_x4",         dict(sig=1, lnb=True,  zw=True,  psig=0, xp=4, gp=0)),
            ("v1_lnb_ps2_zw0_x4_g1",  dict(sig=1, lnb=True,  zw=False, psig=2, xp=4, gp=1)),
            ("v1_lnb_ps2_zw0_x4_g2",  dict(sig=1, lnb=True,  zw=False, psig=2, xp=4, gp=2)),
            ("v1_lnb_ps2_zw1_x4_g1",  dict(sig=1, lnb=True,  zw=True,  psig=2, xp=4, gp=1)),
            ("v2_lnb_zw1_x4",         dict(sig=2, lnb=True,  zw=True,  psig=0, xp=4, gp=0)),
            ("v2_lnb_zw0_x4_g1",      dict(sig=2, lnb=True,  zw=False, psig=0, xp=4, gp=1)),
            ("v2_lnb_ps2_zw0_x4_g1",  dict(sig=2, lnb=True,  zw=False, psig=2, xp=4, gp=1)),
            ("v2_lnb_ps2_zw0_x4_g2",  dict(sig=2, lnb=True,  zw=False, psig=2, xp=4, gp=2)),
            ("v2_lnb_ps2_zw0_x4_g0",  dict(sig=2, lnb=True,  zw=False, psig=2, xp=4, gp=0)),
            ("v3_lnb_zw0_x4_g1",      dict(sig=3, lnb=True,  zw=False, psig=0, xp=4, gp=1)),
        ]

        def apply(d):
            TT.SIGPOLY_OV = d["sig"]
            TT.T2_LN_BATCH = d["lnb"]
            TT.T2_PSIG = d["psig"]
            TT.T2_PSIG_FIRST = bool(d["psig"])
            TT.T2_ABL = 0
            zw = d["zw"]
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else set()
            TT.T2_XPACE = d["xp"]
            TT.T2_GPACE = d["gp"]
            TT.T2_WPACE = 0

        plain_out = None
        acc_info = {}
        for name, d in arms:
            apply(d)
            z = ttnn.clone(z_base)
            assert TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, grid) is not None
            ttnn.synchronize_device(dev)
            out = ttnn.to_torch(z).clone()
            ttnn.deallocate(z)
            if plain_out is None:
                plain_out = out
            eq = bool(torch.equal(out, plain_out))
            rel64 = float(((out.double() - ref64).pow(2).mean().sqrt() / ref64.pow(2).mean().sqrt()).item())
            acc_info[name] = dict(bit_exact=eq, rel64=round(rel64, 6))
            print(f"[CHECK] {name:24s} bit_exact={eq}  rel64={rel64:.6f}", flush=True)

        calls = 14
        def run_one(spec):
            _, d = spec
            apply(d)
            zs = [ttnn.clone(z_base) for _ in range(calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, z in enumerate(zs):
                assert TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, grid) is not None
                if i == calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * calls)
            for z in zs:
                ttnn.deallocate(z)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, arms, run_one, reps=5, calls=calls)
        for name, row in res.items():
            print(f"[TIME ] {name:24s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {acc_info[name]}", flush=True)


if __name__ == "__main__":
    main()
