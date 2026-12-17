#!/usr/bin/env python3
"""Wave 3 T2 probe: Mb=4/8/16 + T2_LN_BATCH + hoisted epilogue reconfig + T2_PSIG + SIGPOLY=2."""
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
    g_dr, z_base, wp, lw, lb = put(g_t), put(z_t), put(wp_t), put(lw_t), put(lb_t)

    y_q = ttnn.to_torch(y_l1).double()
    mean = y_q.mean(-1, keepdim=True)
    var = ((y_q - mean) ** 2).mean(-1, keepdim=True)
    xn = (y_q - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
    ref64 = (xn @ wp_t.double()) * torch.sigmoid(g_t.double()) + z_t.double()

    orig_block = dict(TT.T2_BLOCK)
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)

        # (name, mb, lnb, hoist, psig, abl, grid_ov)
        arms = [
            ("plain_mb4",           4, False, False, 0,  0, None),
            ("lnb_mb4",             4, True,  False, 0,  0, None),
            ("lnb_hoist_mb4",       4, True,  True,  0,  0, None),
            ("lnb_mb8",             8, True,  False, 0,  0, None),
            ("lnb_hoist_mb8",       8, True,  True,  0,  0, None),
            ("lnb_hoist_mb16",     16, True,  True,  0,  0, None),
            ("lnb_hoist_mb16_12x9",16, True,  True,  0,  0, (12, 9)),
            ("lnb_mb8_psig1",       8, True,  True,  1,  0, None),
            ("lnb_mb8_psig2",       8, True,  True,  2,  0, None),
            ("lnb_mb4_psig1",       4, True,  True,  1,  0, None),
            ("lnb_mb4_psig2",       4, True,  True,  2,  0, None),
            ("dram_mb4",            4, False, False, 0, 11, None),
            ("dram_mb8",            8, False, False, 0, 11, None),
        ]

        def apply(mb, lnb, hoist, psig, abl):
            TT.T2_BLOCK = dict(orig_block)
            if mb != 4:
                TT.T2_BLOCK[(4, 4)] = (mb, 4, 1, 4, 1)
            TT.T2_LN_BATCH = lnb
            TT.T2_LN_FUSED = False
            TT.T2_HOIST_RECFG = hoist
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            TT.T2_PSIG_PIPE = 0
            TT.T2_ABL = abl
            TT.T2_ZW = True
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)}

        plain_out = None
        valid_arms = []
        acc_info = {}
        for spec in arms:
            name, mb, lnb, hoist, psig, abl, gov = spec
            apply(mb, lnb, hoist, psig, abl)
            z = ttnn.clone(z_base)
            try:
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, gov or grid)
                assert r is not None, f"declined {name}"
                ttnn.synchronize_device(dev)
                if abl == 0:
                    out = ttnn.to_torch(z).clone()
                    if plain_out is None:
                        plain_out = out
                    eq = bool(torch.equal(out, plain_out))
                    maxd = float((out.float() - plain_out.float()).abs().max().item())
                    rel64 = float(((out.double() - ref64).pow(2).mean().sqrt() / ref64.pow(2).mean().sqrt()).item())
                    acc_info[name] = dict(bit_exact=eq, max_diff=round(maxd, 6), rel64=round(rel64, 6))
                    print(f"[CHECK] {name:22s} bit_exact={eq}  max_diff={maxd:.6f}  rel64={rel64:.6f}", flush=True)
                valid_arms.append(spec)
            except Exception as e:
                print(f"[SKIP ] {name:22s} ERROR: {e}", flush=True)
            finally:
                ttnn.deallocate(z)

        calls = 14
        def run_one(spec):
            _, mb, lnb, hoist, psig, abl, gov = spec
            apply(mb, lnb, hoist, psig, abl)
            zs = [ttnn.clone(z_base) for _ in range(calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, z in enumerate(zs):
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, gov or grid)
                assert r is not None
                if i == calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * calls)
            for z in zs:
                ttnn.deallocate(z)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, valid_arms, run_one, reps=6, calls=calls)
        for name, row in res.items():
            extra = acc_info.get(name, {})
            print(f"[TIME ] {name:22s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {extra}", flush=True)
        print(json.dumps({"event": "t2_w3", "res": res, "acc": acc_info}), flush=True)


if __name__ == "__main__":
    main()
