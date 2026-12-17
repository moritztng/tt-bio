#!/usr/bin/env python3
"""Wave 5 T2 probe: T2_BANK_ROT + T2_RR + T2_ZW=False + V=1/2/3 + g8 (verify cliff elimination & bit-exactness)."""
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

    y_q = ttnn.to_torch(y_l1).double()
    mean = y_q.mean(-1, keepdim=True)
    var = ((y_q - mean) ** 2).mean(-1, keepdim=True)
    xn = (y_q - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
    ref64 = (xn @ wp_t.double()) * torch.sigmoid(g_t.double()) + z_t.double()

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)

        # (name, sigpoly, lnb, psig, zw, brot, rr, g8)
        arms = [
            ("plain_v1",           1, False, 0, True,  False, False, False),
            ("v1_lnb_brot",        1, True,  0, False, True,  False, False),
            ("v1_lnb_brot_rr",     1, True,  0, False, True,  True,  False),
            ("v2_lnb_zw0",         2, True,  0, False, False, False, False),
            ("v2_lnb_brot",        2, True,  0, False, True,  False, False),
            ("v2_lnb_brot_rr",     2, True,  0, False, True,  True,  False),
            ("v2_lnb_p2_brot",     2, True,  2, False, True,  False, False),
            ("v3_lnb_zw0",         3, True,  0, False, False, False, False),
            ("v3_lnb_brot_zw0",    3, True,  0, False, True,  False, False),
            ("v3_lnb_brot_zw1",    3, True,  0, True,  True,  False, False),
            ("v3_lnb_rr_zw0",      3, True,  0, False, False, True,  False),
            ("v3_lnb_brot_rr_zw0", 3, True,  0, False, True,  True,  False),
            ("v3_lnb_p2_brot_rr",  3, True,  2, False, True,  True,  False),
            # With bfp8 g_out (trimul_t1g8)
            ("v2_lnb_brot_g8",     2, True,  0, False, True,  False, True),
            ("v3_lnb_zw0_g8",      3, True,  0, False, False, False, True),
            ("v3_lnb_brot_g8",     3, True,  0, False, True,  False, True),
            ("v3_lnb_brot_rr_g8",  3, True,  0, False, True,  True,  True),
            ("v3_lnb_p2_brot_g8",  3, True,  2, False, True,  False, True),
            ("v3_lnb_p2_rr_g8",    3, True,  2, False, True,  True,  True),
        ]

        def apply(sigpoly, lnb, psig, zw, brot, rr, g8):
            TT.SIGPOLY_OV = sigpoly
            TT.T2_LN_BATCH = lnb
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            TT.T2_ABL = 0
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else set()
            TT.T2_BANK_ROT = brot
            TT.T2_RR = rr

        plain_out = None
        valid_arms = []
        acc_info = {}
        for spec in arms:
            name, sigpoly, lnb, psig, zw, brot, rr, g8 = spec
            apply(sigpoly, lnb, psig, zw, brot, rr, g8)
            z = ttnn.clone(z_base)
            try:
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_b8 if g8 else g_dr, z, ckc, grid)
                assert r is not None, f"declined {name}"
                ttnn.synchronize_device(dev)
                out = ttnn.to_torch(z).clone()
                if plain_out is None:
                    plain_out = out
                eq = bool(torch.equal(out, plain_out))
                rel64 = float(((out.double() - ref64).pow(2).mean().sqrt() / ref64.pow(2).mean().sqrt()).item())
                acc_info[name] = dict(bit_exact=eq, rel64=round(rel64, 6))
                print(f"[CHECK] {name:20s} bit_exact={eq}  rel64={rel64:.6f}", flush=True)
                valid_arms.append(spec)
            except Exception as e:
                print(f"[SKIP ] {name:20s} ERROR: {e}", flush=True)
            finally:
                ttnn.deallocate(z)

        calls = 14
        def run_one(spec):
            _, sigpoly, lnb, psig, zw, brot, rr, g8 = spec
            apply(sigpoly, lnb, psig, zw, brot, rr, g8)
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
            extra = acc_info.get(name, {})
            print(f"[TIME ] {name:20s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {extra}", flush=True)
        print(json.dumps({"event": "t2_w5", "res": res, "acc": acc_info}), flush=True)


if __name__ == "__main__":
    main()
