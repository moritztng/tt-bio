#!/usr/bin/env python3
"""Diagnose the Wave 4 T2 +0.20 ms cliff (lnb_v3 0.76 ms vs lnb_v2 0.56 ms) + test T2_ZW=False, T2_MCAST, bfp8 g_out."""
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
    grid = tuple(T.COMPUTE_GRID_MAIN)
    rng = torch.Generator().manual_seed(43)
    y_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
    g_t = (torch.randn((1, N, N, C), generator=rng) * 0.5).bfloat16()
    z_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
    wp_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
    lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
    lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()

    put = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=mc)
    y_l1 = put(y_t, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
    g_dr = put(g_t)
    g_b8 = put(g_t, ttnn.bfloat8_b)
    z_base, wp, lw, lb = put(z_t), put(wp_t), put(lw_t), put(lb_t)

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)

        # (name, sigpoly, lnb, psig, zw, mcast, g8, abl)
        arms = [
            ("plain_v1_zw1",    1, False, 0, True,  False, False, 0),
            ("lnb_v1_zw1",      1, True,  0, True,  False, False, 0),
            ("lnb_v1_zw0",      1, True,  0, False, False, False, 0),
            ("lnb_v2_zw1",      2, True,  0, True,  False, False, 0),
            ("lnb_v2_zw0",      2, True,  0, False, False, False, 0),
            ("lnb_v3_zw1",      3, True,  0, True,  False, False, 0),
            ("lnb_v3_zw0",      3, True,  0, False, False, False, 0),
            ("lnb_v3_p2_zw0",   3, True,  2, False, False, False, 0),
            ("lnb_v2_p2_zw0",   2, True,  2, False, False, False, 0),
            ("lnb_v3_zw0_mc",   3, True,  0, False, True,  False, 0),
            ("lnb_v3_zw1_g8",   3, True,  0, True,  False, True,  0),
            ("lnb_v3_zw0_g8",   3, True,  0, False, False, True,  0),
            ("lnb_v2_zw0_g8",   2, True,  0, False, False, True,  0),
            # Smoking gun: ABL=16 skips sigmoid on V=1 (compute ~0.41 ms)
            ("lnb_v1_nosig_zw1", 1, True, 0, True,  False, False, 16),
            ("lnb_v1_nosig_zw0", 1, True, 0, False, False, False, 16),
            # Split read vs write on v3_zw1:
            ("lnb_v3_zw1_nowr", 3, True,  0, True,  False, False, 32),
            ("lnb_v3_zw0_nowr", 3, True,  0, False, False, False, 32),
            ("dram_zw1",        1, False, 0, True,  False, False, 11),
            ("dram_zw0",        1, False, 0, False, False, False, 11),
            ("dram_zw0_g8",     1, False, 0, False, False, True,  11),
        ]

        orig_mcast = set(TT.T2_MCAST)

        def apply(sigpoly, lnb, psig, zw, mcast, g8, abl):
            TT.SIGPOLY_OV = sigpoly
            TT.T2_LN_BATCH = lnb
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            TT.T2_ABL = abl
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else set()
            TT.T2_MCAST = (orig_mcast | {(4, 4)}) if mcast else (orig_mcast - {(4, 4)})

        valid_arms = []
        for spec in arms:
            name, sigpoly, lnb, psig, zw, mcast, g8, abl = spec
            apply(sigpoly, lnb, psig, zw, mcast, g8, abl)
            z = ttnn.clone(z_base)
            try:
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_b8 if g8 else g_dr, z, ckc, grid)
                assert r is not None, f"declined {name}"
                ttnn.synchronize_device(dev)
                valid_arms.append(spec)
            except Exception as e:
                print(f"[SKIP ] {name:18s} ERROR: {e}", flush=True)
            finally:
                ttnn.deallocate(z)

        calls = 14
        def run_one(spec):
            _, sigpoly, lnb, psig, zw, mcast, g8, abl = spec
            apply(sigpoly, lnb, psig, zw, mcast, g8, abl)
            g_use = g_b8 if g8 else g_dr
            zs = [ttnn.clone(z_base) for _ in range(calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, z in enumerate(zs):
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_use, z, ckc, grid)
                assert r is not None
                if i == calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * calls)
            for z in zs:
                ttnn.deallocate(z)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, valid_arms, run_one, reps=5, calls=calls)
        for name, row in res.items():
            print(f"[TIME ] {name:18s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})", flush=True)
        print(json.dumps({"event": "t2_cliff", "res": res}), flush=True)


if __name__ == "__main__":
    main()
