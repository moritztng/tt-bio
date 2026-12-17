#!/usr/bin/env python3
"""Per-pipe roofline & screen probe for T2 (and T1 g_out cost) on origin/main (>= PR #62) at S=512, C=128."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]
from perf.bzg_kl_trimul.roofline_probe import clk, run_interleaved

N, C = 512, 128


def probe_t2(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import trimul_tail as TT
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
        g_bf16 = put(g_t, ttnn.bfloat16)
        g_bfp8 = put(g_t, ttnn.bfloat8_b)
        z_base, wp, lw, lb = put(z_t), put(wp_t), put(lw_t), put(lb_t)

        y_q = ttnn.to_torch(y_l1).double()
        mean = y_q.mean(-1, keepdim=True)
        var = ((y_q - mean) ** 2).mean(-1, keepdim=True)
        xn = (y_q - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
        ref64 = (xn @ wp_t.double()) * torch.sigmoid(g_t.double()) + z_t.double()

        orig_block = dict(TT.T2_BLOCK)
        arms = [
            # Shipping main PR #62 defaults: sig6 + psig2 + pf1 + lnb + zw0 + x4 + g2 + SBW=1
            ("t2_ship",           dict(blk=(4, 4, 1, 4, 1), g8=False, h2=False, abl=0,  zw=False, gp=2, ps=2)),
            ("t2_sbw4",           dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=0,  zw=False, gp=2, ps=2)),
            ("t2_sbw4_gp1",       dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=0,  zw=False, gp=1, ps=2)),
            ("t2_sbw4_gp0",       dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=0,  zw=False, gp=0, ps=2)),
            ("t2_sbw4_ps0",       dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=0,  zw=False, gp=1, ps=0)),
            ("t2_sbw4_hifi2",     dict(blk=(4, 4, 1, 4, 4), g8=False, h2=True,  abl=0,  zw=False, gp=2, ps=2)),
            ("t2_mb2_sbw4",       dict(blk=(2, 4, 1, 2, 4), g8=False, h2=False, abl=0,  zw=False, gp=2, ps=2)),
            ("t2_mb2_sbw4_gp1",   dict(blk=(2, 4, 1, 2, 4), g8=False, h2=False, abl=0,  zw=False, gp=1, ps=2)),
            ("t2_sbw4_g8",        dict(blk=(4, 4, 1, 4, 4), g8=True,  h2=False, abl=0,  zw=False, gp=2, ps=2)),
            ("t2_sbw4_g8_gp4",    dict(blk=(4, 4, 1, 4, 4), g8=True,  h2=False, abl=0,  zw=False, gp=4, ps=2)),
            ("t2_sbw4_g8_ps0",    dict(blk=(4, 4, 1, 4, 4), g8=True,  h2=False, abl=0,  zw=False, gp=2, ps=0)),
            ("t2_sbw4_g8_h2",     dict(blk=(4, 4, 1, 4, 4), g8=True,  h2=True,  abl=0,  zw=False, gp=2, ps=2)),
            # Per-pipe ablations on shipping / SBW=4
            ("dram_bf16g",        dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=11, zw=False, gp=2, ps=0)),
            ("dram_bfp8g",        dict(blk=(4, 4, 1, 4, 4), g8=True,  h2=False, abl=11, zw=False, gp=2, ps=0)),
            ("nowr_sbw4",         dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=32, zw=False, gp=2, ps=2)),
            ("comp_sbw4_no_ln",   dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=97, zw=False, gp=0, ps=2)),
            ("comp_sbw4_no_mm",   dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=98, zw=False, gp=0, ps=2)),
            ("comp_sbw4_no_epi",  dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=104,zw=False, gp=0, ps=2)),
            ("floor_sbw4",        dict(blk=(4, 4, 1, 4, 4), g8=False, h2=False, abl=107,zw=False, gp=0, ps=0)),
        ]

        def apply(d):
            TT.T2_BLOCK.clear()
            TT.T2_BLOCK.update(orig_block)
            TT.T2_BLOCK[(4, 4)] = d["blk"]
            TT.T2_HIFI2 = d["h2"]
            TT.T2_ABL = d["abl"]
            TT.T2_ZW = d["zw"]
            TT.T2_PSIG = d["ps"]
            TT.T2_PSIG_FIRST = bool(d["ps"])
            TT.T2_LN_BATCH = True
            TT.T2_XPACE = 4
            TT.T2_GPACE = d["gp"]
            TT.T2_WPACE = 0

        ship_out = None
        acc = {}
        valid = []
        for spec in arms:
            name, d = spec
            apply(d)
            g_use = g_bfp8 if d["g8"] else g_bf16
            z = ttnn.clone(z_base)
            try:
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_use, z, ckc, grid)
                assert r is not None, f"declined {name}"
                ttnn.synchronize_device(dev)
                if d["abl"] == 0:
                    out = ttnn.to_torch(z).clone()
                    if ship_out is None:
                        ship_out = out
                    eq = bool(torch.equal(out, ship_out))
                    maxd = float((out.float() - ship_out.float()).abs().max().item())
                    rel64 = float(((out.double() - ref64).pow(2).mean().sqrt() / ref64.pow(2).mean().sqrt()).item())
                    acc[name] = dict(eq=eq, maxd=round(maxd, 6), rel64=round(rel64, 6))
                    print(f"[CHECK] {name:20s} eq={eq} maxd={maxd:.6f} rel64={rel64:.6f}", flush=True)
                valid.append(spec)
            except Exception as exc:
                print(f"[SKIP ] {name:20s} err={exc}", flush=True)
            finally:
                ttnn.deallocate(z)

        def run_one(spec):
            _, d = spec
            apply(d)
            g_use = g_bfp8 if d["g8"] else g_bf16
            zs = [ttnn.clone(z_base) for _ in range(args.calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, z in enumerate(zs):
                assert TT.fused_tail_ln(y_l1, lw, lb, wp, g_use, z, ckc, grid) is not None
                if i == args.calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
            for z in zs:
                ttnn.deallocate(z)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, valid, run_one, reps=args.reps, calls=args.calls)
        for name, row in res.items():
            print(f"[TIME ] {name:20s} ms={row['ms']:7.4f} delta={row['delta']:+7.4f} mhz={row['mhz']:4.0f} (min {row['min_mhz']}) {acc.get(name, {})}", flush=True)
        print(json.dumps({"event": "t2_roof", "res": res, "acc": acc}), flush=True)


def probe_t1(dev, torch, ttnn, T, boltz2, args):
    """Measure exact cost of g_out in shipping T1: bf16 g_out vs bfp8 g_out vs T1_NOG=1 (no g_out)."""
    from tt_bio import trimul_tail as TT
    from perf.bzg_astra import placement as PL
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
        grid = tuple(T.COMPUTE_GRID_MAIN)

        orig_g8_keys = set(TT.T1_G8_KEYS)
        arms = [
            ("t1_ship_bf16g", dict(nog=0, g8=False, il=None)),
            ("t1_g8_bfp8g",   dict(nog=0, g8=True,  il=None)),
            ("t1_nog_il4",    dict(nog=1, g8=False, il=None)),
            ("t1_nog_il8",    dict(nog=1, g8=False, il=8)),
        ]

        def call(d):
            TT.T1_NOG = d["nog"]
            TT.T1_G8 = d["g8"]
            TT.T1_G8_KEYS = orig_g8_keys | ({(4, 8, 4)} if d["g8"] else set())
            TT.T1_ROWS = d["il"] or 0
            outs = TT.fused_in_ln(base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo,
                                  ckc, grid, mask=m, g8=d["g8"])
            assert outs is not None, f"T1 declined {d}"
            return outs

        ship_ab = None
        for name, d in arms:
            outs = call(d)
            ttnn.synchronize_device(dev)
            ra, rb = ttnn.to_torch(outs[0]).clone(), ttnn.to_torch(outs[1]).clone()
            if ship_ab is None:
                ship_ab = (ra, rb)
            eq_a, eq_b = bool(torch.equal(ra, ship_ab[0])), bool(torch.equal(rb, ship_ab[1]))
            print(f"[T1CHK] {name:16s} eq_a={eq_a} eq_b={eq_b} a_mc={outs[0].memory_config().buffer_type} g_dt={outs[2].dtype}", flush=True)
            for t in outs:
                ttnn.deallocate(t)

        def run_one(spec):
            _, d = spec
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(args.calls):
                outs = call(d)
                if i == args.calls // 2:
                    clock = clk()
                for t in outs:
                    ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
            return (time.perf_counter_ns() - t0) / (1e6 * args.calls), clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, arms, run_one, reps=args.reps, calls=args.calls)
        for name, row in res.items():
            print(f"[T1TIM] {name:16s} ms={row['ms']:7.4f} delta={row['delta']:+7.4f} mhz={row['mhz']:4.0f} (min {row['min_mhz']})", flush=True)
        print(json.dumps({"event": "t1_roof", "res": res}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="t2", choices=["t2", "t1"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--calls", type=int, default=14)
    args = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, tenstorrent as T
    dev = T.get_device()
    print(json.dumps({"event": "start", "only": args.only, "grid": list(T.COMPUTE_GRID_MAIN),
                      "mhz": clk(), "load": round(os.getloadavg()[0], 2)}), flush=True)
    if args.only == "t2":
        probe_t2(dev, torch, ttnn, T, boltz2, args)
    else:
        probe_t1(dev, torch, ttnn, T, boltz2, args)


if __name__ == "__main__":
    main()
