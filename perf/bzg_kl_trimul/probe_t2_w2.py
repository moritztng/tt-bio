#!/usr/bin/env python3
"""Wave 2 T2 (trimul_tail_res) fused Phase-4 LN + 4-tile chunked packer sigmoid probe on .33."""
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

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)

        # (name, psig, ln_batch, ln_fused, psig_pipe, abl, zw)
        arms = [
            ("plain",                0, False, False, 0,  0, True),
            ("ln_batch",             0, True,  False, 0,  0, True),
            ("ln_fused",             0, True,  True,  0,  0, True),
            ("ln_fused+psig1",       1, True,  True,  0,  0, True),
            ("ln_fused+psig2",       2, True,  True,  0,  0, True),
            ("ln_batch+pipe2_p1",    1, True,  False, 2,  0, True),
            ("ln_batch+pipe2_p2",    2, True,  False, 2,  0, True),
            ("ln_fused+pipe2_p1",    1, True,  True,  2,  0, True),
            ("ln_fused+pipe2_p2",    2, True,  True,  2,  0, True),
            ("cmp_ln_batch",         0, True,  False, 0, 96, False),
            ("cmp_ln_fused",         0, True,  True,  0, 96, False),
            ("cmp_fused+pipe2_p2",   2, True,  True,  2, 96, False),
            ("dram_only",            0, False, False, 0, 11, True),
        ]

        plain_out = None
        acc_info = {}
        for name, psig, lnb, lnf, pipe, abl, zw in arms:
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            TT.T2_LN_BATCH = lnb
            TT.T2_LN_FUSED = lnf
            TT.T2_PSIG_PIPE = pipe
            TT.T2_ABL = abl
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else {(10, 10)}
            z = ttnn.clone(z_base)
            r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, grid)
            assert r is not None, f"fused_tail_ln returned None for {name}"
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
            ttnn.deallocate(z)

        calls = 14
        def run_one(spec):
            _, psig, lnb, lnf, pipe, abl, zw = spec
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            TT.T2_LN_BATCH = lnb
            TT.T2_LN_FUSED = lnf
            TT.T2_PSIG_PIPE = pipe
            TT.T2_ABL = abl
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else {(10, 10)}
            zs = [ttnn.clone(z_base) for _ in range(calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, z in enumerate(zs):
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, grid)
                assert r is not None
                if i == calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * calls)
            for z in zs:
                ttnn.deallocate(z)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, arms, run_one, reps=6, calls=calls)
        for name, row in res.items():
            extra = acc_info.get(name, {})
            print(f"[TIME ] {name:22s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {extra}", flush=True)
        print(json.dumps({"event": "t2_w2", "res": res, "acc": acc_info}), flush=True)


if __name__ == "__main__":
    main()
