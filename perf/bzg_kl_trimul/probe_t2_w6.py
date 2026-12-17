#!/usr/bin/env python3
"""Wave 6 T2 probe: NOC credit pacing (XPACE/GPACE/WPACE) + LUT2 scale/breakpoint verify."""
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
    put = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=mc)

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)

        # 1. Exact hardware check of sigmoid_lut2 modes 0, 1, 2 across g in [-8, 8]
        # Build y_probe so LN(y)@wp == 1.0 everywhere (ln_w=0, ln_b=1/C, wp=1 -> (1/C)*C = 1.0), z=0.
        N0 = 64
        yp = put(torch.randn((1, N0, N0, C)).bfloat16(), ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
        lwp = put(torch.zeros((1, C)).bfloat16())
        lbp = put(torch.full((1, C), 1.0 / C).bfloat16())
        wpp = put(torch.ones((C, C)).bfloat16())
        g_lin = torch.linspace(-8.0, 8.0, N0 * N0 * C).reshape(1, N0, N0, C).bfloat16()
        gp = put(g_lin)
        zp0 = put(torch.zeros((1, N0, N0, C)).bfloat16())
        g_f64 = g_lin.double()
        sig_ref = torch.sigmoid(g_f64)
        for mode in (0, 1, 2):
            TT.SIGPOLY_OV = 3
            TT.SIGLUT2_MODE = mode
            TT.T2_LN_BATCH = True
            TT.T2_PSIG = 0
            TT.T2_PSIG_FIRST = False
            TT.T2_ABL = 0
            TT.T2_ZW = False
            TT.T2_ZW_KEYS = set()
            TT.T2_BANK_ROT = False
            TT.T2_RR = False
            TT.T2_XPACE = TT.T2_GPACE = TT.T2_WPACE = 0
            zt = ttnn.clone(zp0)
            r = TT.fused_tail_ln(yp, lwp, lbp, wpp, gp, zt, ckc, grid)
            assert r is not None
            ttnn.synchronize_device(dev)
            out = ttnn.to_torch(zt).double()
            ttnn.deallocate(zt)
            err = (out - sig_ref).abs()
            # Probe exact error on bands |x| in [0,2], [2,4], [4,6], [6,8] to see real hardware bp4!
            ax = g_f64.abs()
            bands = {}
            for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 8)]:
                m = (ax >= lo) & (ax < hi)
                bands[f"[{lo},{hi})"] = round(float(err[m].max().item()), 6)
            rms = float((out - sig_ref).pow(2).mean().sqrt().item())
            print(f"[LUT2 ] mode={mode} max_err={float(err.max()):.6f} rms={rms:.6f} bands={bands}", flush=True)
        for t in (yp, lwp, lbp, wpp, gp, zp0):
            ttnn.deallocate(t)

        # 2. Main S=512 C=128 T2 NOC pacing + cliff sweep
        rng = torch.Generator().manual_seed(43)
        y_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
        g_t = (torch.randn((1, N, N, C), generator=rng) * 1.0).bfloat16()
        z_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
        wp_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
        lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
        lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()

        y_l1 = put(y_t, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
        g_dr = put(g_t)
        g_b8 = put(g_t, ttnn.bfloat8_b)
        z_base, wp, lw, lb = put(z_t), put(wp_t), put(lw_t), put(lb_t)

        y_q = ttnn.to_torch(y_l1).double()
        mean = y_q.mean(-1, keepdim=True)
        var = ((y_q - mean) ** 2).mean(-1, keepdim=True)
        xn = (y_q - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
        ref64 = (xn @ wp_t.double()) * torch.sigmoid(g_t.double()) + z_t.double()

        # (name, dict of knobs)
        arms = [
            ("plain_v1",              dict(sig=1, lnb=False, zw=True)),
            # Bit-exact V=1 + pacing
            ("v1_lnb_zw1",            dict(sig=1, lnb=True,  zw=True)),
            ("v1_lnb_zw1_x4",         dict(sig=1, lnb=True,  zw=True,  xp=4)),
            ("v1_lnb_zw1_x4_g4_w4",   dict(sig=1, lnb=True,  zw=True,  xp=4, gp=4, wp=4)),
            ("v1_lnb_zw0_x4_g8_w8",   dict(sig=1, lnb=True,  zw=False, xp=4, gp=8, wp=8)),
            # V=3 bf16 g: does pacing kill the +0.17 ms cliff?!
            ("v3_bf16_nopace",        dict(sig=3, lnb=True,  zw=False)),
            ("v3_bf16_x4",            dict(sig=3, lnb=True,  zw=False, xp=4)),
            ("v3_bf16_x4_g16",        dict(sig=3, lnb=True,  zw=False, xp=4, gp=16)),
            ("v3_bf16_x4_g8",         dict(sig=3, lnb=True,  zw=False, xp=4, gp=8)),
            ("v3_bf16_x4_g4",         dict(sig=3, lnb=True,  zw=False, xp=4, gp=4)),
            ("v3_bf16_x4_g8_w8",      dict(sig=3, lnb=True,  zw=False, xp=4, gp=8, wp=8)),
            ("v3_bf16_x4_g4_w4",      dict(sig=3, lnb=True,  zw=False, xp=4, gp=4, wp=4)),
            ("v3_bf16_zw1_x4_g4_w4",  dict(sig=3, lnb=True,  zw=True,  xp=4, gp=4, wp=4)),
            ("v3_bf16_zw1_x4_g8_w8",  dict(sig=3, lnb=True,  zw=True,  xp=4, gp=8, wp=8)),
            # V=2 + PSIG=2 bf16 g with pacing
            ("v2_p2_bf16_x4_g8_w8",   dict(sig=2, lnb=True,  zw=False, psig=2, xp=4, gp=8, wp=8)),
            # V=3 bfp8 g with pacing
            ("v3_g8_nopace",          dict(sig=3, lnb=True,  zw=False, g8=True)),
            ("v3_g8_x4",              dict(sig=3, lnb=True,  zw=False, g8=True, xp=4)),
            ("v3_g8_x4_g8",           dict(sig=3, lnb=True,  zw=False, g8=True, xp=4, gp=8)),
            ("v3_g8_x4_g8_w8",        dict(sig=3, lnb=True,  zw=False, g8=True, xp=4, gp=8, wp=8)),
            ("v3_g8_x4_g4_w4",        dict(sig=3, lnb=True,  zw=False, g8=True, xp=4, gp=4, wp=4)),
            ("v3_g8_zw1_x4_g4_w4",    dict(sig=3, lnb=True,  zw=True,  g8=True, xp=4, gp=4, wp=4)),
            ("v3_g8_p2_x4_g8_w8",     dict(sig=3, lnb=True,  zw=False, g8=True, psig=2, xp=4, gp=8, wp=8)),
            # LUT2 mode 1 vs mode 2 rel64 check
            ("v3_m1_g8_x4_g8_w8",     dict(sig=3, lnb=True,  zw=False, g8=True, lmode=1, xp=4, gp=8, wp=8)),
            # DRAM roof with pacing
            ("dram_bf16_nopace",      dict(sig=3, lnb=True,  zw=False, abl=31)),
            ("dram_bf16_x4_g8_w8",    dict(sig=3, lnb=True,  zw=False, abl=31, xp=4, gp=8, wp=8)),
            ("dram_g8_x4_g8_w8",      dict(sig=3, lnb=True,  zw=False, g8=True, abl=31, xp=4, gp=8, wp=8)),
        ]

        def apply(d):
            TT.SIGPOLY_OV = d.get("sig", 1)
            TT.SIGLUT2_MODE = d.get("lmode", 2)
            TT.T2_LN_BATCH = d.get("lnb", False)
            psig = d.get("psig", 0)
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            TT.T2_ABL = d.get("abl", 0)
            zw = d.get("zw", False)
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else set()
            TT.T2_BANK_ROT = False
            TT.T2_RR = False
            TT.T2_XPACE = d.get("xp", 0)
            TT.T2_GPACE = d.get("gp", 0)
            TT.T2_WPACE = d.get("wp", 0)

        plain_out = None
        valid_arms = []
        acc_info = {}
        for name, d in arms:
            apply(d)
            z = ttnn.clone(z_base)
            try:
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_b8 if d.get("g8") else g_dr, z, ckc, grid)
                assert r is not None, f"declined {name}"
                ttnn.synchronize_device(dev)
                if d.get("abl", 0) == 0:
                    out = ttnn.to_torch(z).clone()
                    if plain_out is None:
                        plain_out = out
                    eq = bool(torch.equal(out, plain_out))
                    rel64 = float(((out.double() - ref64).pow(2).mean().sqrt() / ref64.pow(2).mean().sqrt()).item())
                    acc_info[name] = dict(bit_exact=eq, rel64=round(rel64, 6))
                    print(f"[CHECK] {name:24s} bit_exact={eq}  rel64={rel64:.6f}", flush=True)
                valid_arms.append((name, d))
            except Exception as e:
                print(f"[SKIP ] {name:24s} ERROR: {e}", flush=True)
            finally:
                ttnn.deallocate(z)

        calls = 14
        def run_one(spec):
            _, d = spec
            apply(d)
            g_use = g_b8 if d.get("g8") else g_dr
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
            print(f"[TIME ] {name:24s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {extra}", flush=True)
        print(json.dumps({"event": "t2_w6", "res": res, "acc": acc_info}), flush=True)


if __name__ == "__main__":
    main()
