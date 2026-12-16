#!/usr/bin/env python3
"""Wave 5 T1 probe: push DM + compute overlap (T1_WFL, T1_NB, T1_ZPRE, T1_ZIL, T1_DBL_OUT, T1_G8, V=1/2/3, IL=4/8/16)."""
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
    a_ref = ab64[..., :C].permute(0, 3, 1, 2)
    b_ref = ab64[..., C:].permute(0, 3, 1, 2)
    go_ref = xn64 @ wgo_t.double()
    refs = (a_ref, b_ref, go_ref)

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)
        orig_nb = dict(TT.T1_NB)

        # (name, sigpoly, il, rr, lnb, dl1a, qord, dbl, wfl, nb, zpre, zil, g8, abl)
        arms = [
            ("plain_il4",            1,  4, False, False, False, 0, False, 0, 2, 2, 0, False, 0),
            # Bit-exact V=1 best combinations
            ("v1_il4_lnb_wfl",       1,  4, False, True,  True,  1, True,  1, 4, 2, 0, False, 0),
            ("v1_il8_rr_dbl_wfl",    1,  8, True,  True,  True,  1, True,  1, 4, 2, 0, False, 0),
            ("v1_il16_rr_dbl_wfl",   1, 16, True,  True,  True,  1, True,  1, 4, 2, 0, False, 0),
            # V=2 (poly6, ~fp64 accuracy)
            ("v2_il4_lnb_dbl_wfl",   2,  4, False, True,  True,  1, True,  1, 4, 2, 0, False, 0),
            ("v2_il8_rr_dbl_wfl",    2,  8, True,  True,  True,  1, True,  1, 4, 2, 0, False, 0),
            ("v2_il16_rr_dbl_wfl",   2, 16, True,  True,  True,  1, True,  1, 4, 2, 0, False, 0),
            # V=3 (BH LUT2) DM tuning sweep on IL=16 RR DBL
            ("v3_il16_rr_dbl",       3, 16, True,  True,  True,  1, True,  0, 2, 2, 0, False, 0),
            ("v3_il16_rr_dbl_wfl",   3, 16, True,  True,  True,  1, True,  1, 2, 2, 0, False, 0),
            ("v3_il16_rr_dbl_nb4",   3, 16, True,  True,  True,  1, True,  1, 4, 2, 0, False, 0),
            ("v3_il16_rr_dbl_nb8",   3, 16, True,  True,  True,  1, True,  1, 8, 2, 0, False, 0),
            ("v3_il16_rr_dbl_zp4",   3, 16, True,  True,  True,  1, True,  1, 4, 4, 0, False, 0),
            ("v3_il16_rr_dbl_zil1",  3, 16, True,  True,  True,  1, True,  1, 4, 2, 1, False, 0),
            ("v3_il16_rr_dbl_g8",    3, 16, True,  True,  True,  1, True,  1, 4, 2, 0, True,  0),
            ("v3_il8_rr_dbl_wfl",    3,  8, True,  True,  True,  1, True,  1, 4, 2, 0, False, 0),
            ("v3_il8_rr_dbl_g8",     3,  8, True,  True,  True,  1, True,  1, 4, 2, 0, True,  0),
            ("v3_il4_dbl_wfl_g8",    3,  4, False, True,  True,  1, True,  1, 4, 2, 0, True,  0),
            # DM-only ceilings (ABL=15)
            ("dm_il16_wfl_nb4",      3, 16, True,  True,  True,  1, True,  1, 4, 2, 0, False, 15),
            ("dm_il16_wfl_nb8",      3, 16, True,  True,  True,  1, True,  1, 8, 2, 0, False, 15),
            ("dm_il16_wfl_nb4_g8",   3, 16, True,  True,  True,  1, True,  1, 4, 2, 0, True,  15),
            ("dm_il16_nogath",       3, 16, True,  True,  True,  1, True,  1, 4, 2, 0, False, 15 | 32),
        ]

        def apply(sigpoly, il, rr, lnb, dl1a, qord, dbl, wfl, nb, zpre, zil, g8, abl):
            TT.SIGPOLY_OV = sigpoly
            TT.T1_ROWS = il
            TT.T1_RR = rr
            TT.T1_LN_BATCH = lnb
            TT.T1_DIRECT_L1_A = dl1a
            TT.T1_Q_ORDER = qord
            TT.T1_DBL_OUT = dbl
            TT.T1_WFL = wfl
            TT.T1_NB = {**orig_nb, (4, 8, 4): nb}
            TT.T1_ZPRE = zpre
            TT.T1_ZIL = zil
            TT.T1_G8 = g8
            TT.T1_PIPE_G = False
            TT.T1_PSIG_NOSTALL = (sigpoly != 1) or lnb
            TT.T1_ABL = abl
            TT.T1_L1_OUTPUT = "auto"

        plain_outs = None
        valid_arms = []
        acc_info = {}
        for spec in arms:
            name = spec[0]
            apply(*spec[1:])
            try:
                outs = TT.fused_in_ln(z, lw, lb, wpT, wgT, wgo, mask, ckc, grid)
                assert outs is not None, f"declined {name}"
                ttnn.synchronize_device(dev)
                if spec[-1] == 0:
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
                valid_arms.append(spec)
            except Exception as e:
                print(f"[SKIP ] {name:22s} ERROR: {e}", flush=True)

        calls = 12
        def run_one(spec):
            apply(*spec[1:])
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(calls):
                outs = TT.fused_in_ln(z, lw, lb, wpT, wgT, wgo, mask, ckc, grid)
                assert outs is not None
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
        print(json.dumps({"event": "t1_w5", "res": res, "acc": acc_info}), flush=True)


if __name__ == "__main__":
    main()
