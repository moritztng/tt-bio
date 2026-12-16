#!/usr/bin/env python3
"""Per-pipe roofline & stage-ablation probe for all 4 TriMul kernels on main (>= PR #53) at S=512, c_z=128.

Measures on Blackhole Galaxy (12x10 = 120 cores, AICLK sampled during timed loops):
  1. Full TriangleMultiplication (outgoing + incoming) on untouched main defaults
  2. T1 (trimul_in_t1, a in L1, 4-row split, nb=32, mcast, psig_first) + per-stage ABL + bit-exact knob screen
  3. bmm_res (outgoing TA=0 TB=1 depth=2 a_depth=1; incoming TA=1 TB=0 depth=1 a_depth=2 ag=4; a L1, b DRAM, x bfp8 L1) + ABL
  4. permute_back_pk (x bfp8 L1 -> y bfp8 L1) + ABL + WG/RR/ORD screen
  5. T2 (trimul_tail_res fused_tail_ln, y bfp8 L1, g DRAM, z DRAM, T2_MCAST, T2_ZW) + ABL + knob screen
"""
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

N, C = 512, 128
_CLK_PATH = None


def clk() -> int:
    global _CLK_PATH
    if _CLK_PATH is None:
        from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
        nodes = umd_index_to_dev_node()
        idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", ""))[0]
        _CLK_PATH = f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"
    return int(Path(_CLK_PATH).read_text())


def emit(event: str, **rec):
    print(json.dumps(dict(event=event, **rec)), flush=True)


def run_interleaved(dev, ttnn, arms, fn, reps=6, calls=12):
    """Run arms interleaved (rep 0 = warmup discarded). fn(spec) returns (ms_per_call, mhz, load)."""
    samples = {s[0]: [] for s in arms}
    for rep in range(reps + 1):
        order = arms if rep % 2 == 0 else arms[::-1]
        for spec in order:
            ms, mhz, ld = fn(spec)
            if rep > 0:
                samples[spec[0]].append((ms, mhz, ld))
    out = {}
    base = samples[arms[0][0]]
    for spec in arms:
        name = spec[0]
        rows = samples[name]
        med = statistics.median(r[0] for r in rows)
        d = statistics.median(r[0] - b[0] for r, b in zip(rows, base))
        out[name] = dict(
            ms=round(med, 4),
            delta=round(d, 4),
            mhz=statistics.median(r[1] for r in rows),
            min_mhz=min(r[1] for r in rows),
            max_load=round(max(r[2] for r in rows), 2),
        )
    return out


def probe_module(dev, torch, ttnn, T, boltz2, args):
    from perf.bzg_astra import placement as PL
    weights, z_t, mask_t = PL.fixture(torch)
    base = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m = ttnn.from_torch(mask_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        mods = {
            "outgoing": T.TriangleMultiplication(False, weights, cfg),
            "incoming": T.TriangleMultiplication(True, weights, cfg),
        }
        for mod in mods.values():
            mod.mask01 = True

        arms = [("outgoing",), ("incoming",)]

        def run_one(spec):
            mod = mods[spec[0]]
            xs = [ttnn.clone(base) for _ in range(args.calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, x in enumerate(xs):
                mod(x, m, add_to_input=True)
                if i == args.calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
            for x in xs:
                ttnn.deallocate(x)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, arms, run_one, reps=args.reps, calls=args.calls)
        emit("module", **res)
    for t in (base, m):
        ttnn.deallocate(t)


def probe_t1(dev, torch, ttnn, T, boltz2, args):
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

        def call_t1_raw(il, nb, split, mcast, abl, wfl, zpre, zil, ln_blk, psig_first, l1_a=True):
            # Build & invoke _build_t1 directly so ABL works with a in L1 without modifying tt_bio.
            TT.T1_ABL = abl
            TT.T1_WFL = wfl
            TT.T1_ZPRE = zpre
            TT.T1_ZIL = zil
            TT.T1_LN_BLK = ln_blk
            TT.T1_PSIG_FIRST = psig_first
            TT.T1_L1_OUTPUT = "a" if l1_a else ""
            a_mc = ttnn.L1_MEMORY_CONFIG if l1_a else ttnn.DRAM_MEMORY_CONFIG
            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, a_mc)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            key = ("probe_t1", l1_a, il, nb, split, mcast, abl, wfl, zpre, zil, ln_blk, psig_first)
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo, outs, grid, ckc, m, 1e-5,
                    il, nb, False, 0, 0, None, split, mcast, False, False, (0, 8, 0, 4), None, False)
            reader, writer, _ = entry["kernels"]
            reader.common_runtime_args = [
                base.buffer_address(), wpT.buffer_address(), wgT.buffer_address(), wgo.buffer_address(),
                mod.in_norm_weight.buffer_address(), mod.in_norm_bias.buffer_address(), m.buffer_address()
            ] + ([oa.buffer_address(), ob.buffer_address()] if split else []) + entry["mc"]
            writer.common_runtime_args = [o.buffer_address() for o in outs]
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            ttnn.generic_op([base, wpT, wgT, wgo, mod.in_norm_weight, mod.in_norm_bias, m] + outs, pd)
            return oa, ob, og

        # (name, il, nb, split, mcast, abl, wfl, zpre, zil, ln_blk, psig_first, l1_a, check_eq)
        arms = [
            ("t1_default_aL1",   4, 32, True, True,   0, 0, 2, 0, 1, True, True,  True),
            ("t1_dram_il4",      4, 32, True, True,   0, 0, 2, 0, 1, True, False, True),
            # Bit-exact knob screen on a in L1
            ("t1_wfl1",          4, 32, True, True,   0, 1, 2, 0, 1, True, True,  True),
            ("t1_wfl1_zpre4",    4, 32, True, True,   0, 1, 4, 0, 1, True, True,  True),
            ("t1_wfl1_zil1",     4, 32, True, True,   0, 1, 2, 1, 1, True, True,  True),
            ("t1_wfl1_lnblk4",   4, 32, True, True,   0, 1, 2, 0, 4, True, True,  True),
            ("t1_nb8_wfl1",      4,  8, True, True,   0, 1, 2, 0, 1, True, True,  True),
            ("t1_nb16_wfl1",     4, 16, True, True,   0, 1, 2, 0, 1, True, True,  True),
            ("t1_il8_nb32_wfl1", 8, 32, True, True,   0, 1, 2, 0, 1, True, True,  True),
            ("t1_il8_nb16_wfl1", 8, 16, True, True,   0, 1, 2, 0, 1, True, True,  True),
            # Stage ablations on default a in L1 (il=4, nb=32, split=True)
            ("abl_no_ln_1",      4, 32, True, True,   1, 0, 2, 0, 1, True, True,  False),
            ("abl_no_gout_2",    4, 32, True, True,   2, 0, 2, 0, 1, True, True,  False),
            ("abl_no_abmm_4",    4, 32, True, True,   4, 0, 2, 0, 1, True, True,  False),
            ("abl_no_gate_8",    4, 32, True, True,   8, 0, 2, 0, 1, True, True,  False),
            ("abl_no_sig_512",   4, 32, True, True, 512, 0, 2, 0, 1, True, True,  False),
            ("abl_dram_only_15", 4, 32, True, True,  15, 0, 2, 0, 1, True, True,  False),
            ("abl_no_zrd_16",    4, 32, True, True,  16, 0, 2, 0, 1, True, True,  False),
            ("abl_no_gath_32",   4, 32, True, True,  32, 0, 2, 0, 1, True, True,  False),
            ("abl_no_wr_64",     4, 32, True, True,  64, 0, 2, 0, 1, True, True,  False),
            ("abl_comp_only_112",4, 32, True, True, 112, 0, 2, 0, 1, True, True,  False),
            ("abl_floor_127",    4, 32, True, True, 127, 0, 2, 0, 1, True, True,  False),
        ]

        ctrl = None
        live = []
        for spec in arms:
            name, il, nb, sp, mc, abl, wfl, zpre, zil, ln_blk, pf, l1a, chk = spec
            if chk:
                # Fresh poisoned outputs so stale L1/DRAM bytes can never mask a missing write.
                oa = ttnn.full(ttnn.Shape([1, C, N, N]), 123.0, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                               ttnn.L1_MEMORY_CONFIG if l1a else ttnn.DRAM_MEMORY_CONFIG)
                ob = ttnn.full(ttnn.Shape([1, C, N, N]), 123.0, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                               ttnn.DRAM_MEMORY_CONFIG)
                og = ttnn.full(ttnn.Shape([1, N, N, C]), 123.0, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                               ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(oa); ttnn.deallocate(ob); ttnn.deallocate(og)
            try:
                oa, ob, og = call_t1_raw(il, nb, sp, mc, abl, wfl, zpre, zil, ln_blk, pf, l1a)
                ttnn.synchronize_device(dev)
            except Exception as exc:
                emit("t1_skip", name=name, err=str(exc)[:160])
                continue
            if chk:
                ra, rb, rg = ttnn.to_torch(oa).contiguous(), ttnn.to_torch(ob).contiguous(), ttnn.to_torch(og).contiguous()
                if ctrl is None:
                    ctrl = (ra, rb, rg)
                eq = bool(torch.equal(ra, ctrl[0]) and torch.equal(rb, ctrl[1]) and torch.equal(rg, ctrl[2]))
                emit("t1_check", name=name, equal=eq)
                assert eq, f"T1 mismatch on {name}"
            for t in (oa, ob, og):
                ttnn.deallocate(t)
            live.append(spec)

        def run_one(spec):
            name, il, nb, sp, mc, abl, wfl, zpre, zil, ln_blk, pf, l1a, _ = spec
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(args.calls):
                oa, ob, og = call_t1_raw(il, nb, sp, mc, abl, wfl, zpre, zil, ln_blk, pf, l1a)
                if i == args.calls // 2:
                    clock = clk()
                for t in (oa, ob, og):
                    ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, live, run_one, reps=args.reps, calls=args.calls)
        emit("t1_summary", **res)
        # Restore defaults
        TT.T1_ABL, TT.T1_WFL, TT.T1_ZPRE, TT.T1_ZIL, TT.T1_LN_BLK = 0, 0, 2, 0, 1
        TT.T1_PSIG_FIRST, TT.T1_L1_OUTPUT = True, "auto"
        for t in (wpT, wgT):
            ttnn.deallocate(t)
    for t in (base, m):
        ttnn.deallocate(t)


def probe_bmm_pb_t2(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import bmm_res as BR, permute_back_pk as PB, trimul_tail as TT
    grid = tuple(T.COMPUTE_GRID_MAIN)
    rng = torch.Generator().manual_seed(42)
    a_t = (torch.randn((1, C, N, N), generator=rng) * 0.2).bfloat16()
    b_t = (torch.randn((1, C, N, N), generator=rng) * 0.2).bfloat16()
    a_l1 = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                           memory_config=ttnn.L1_MEMORY_CONFIG)
    b_dr = ttnn.from_torch(b_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ecfg = T._trimul_einsum_ckc(cfg)

        # --- bmm_res outgoing (TA=0, TB=1) & incoming (TA=1, TB=0) ---
        for label, ta, tb, dep, ad, ag, bud in (
            ("bmm_out", False, True, 2, 1, 0, 602000),
            ("bmm_in",  True, False, 1, 2, 4, 580 * 1024),
        ):
            arms = [
                (f"{label}_real",      0),
                (f"{label}_no_mm_1",   1),
                (f"{label}_no_wr_2",   2),
                (f"{label}_no_a_4",    4),
                (f"{label}_no_b_8",    8),
                (f"{label}_comp_14",  14),
                (f"{label}_floor_15", 15),
            ]

            def run_bmm(spec):
                abl = spec[1]
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i in range(args.calls):
                    o = BR.matmul(a_l1, b_dr, compute_kernel_config=ecfg, transpose_a=ta, transpose_b=tb,
                                  split=2, budget=bud, depth=dep, abl=abl, tail_split=4, a_depth=ad, ta_ag=ag,
                                  out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                    assert o is not None, f"bmm_res declined {spec}"
                    if i == args.calls // 2:
                        clock = clk()
                    ttnn.deallocate(o)
                ttnn.synchronize_device(dev)
                return (time.perf_counter_ns() - t0) / (1e6 * args.calls), clock, os.getloadavg()[0]

            res = run_interleaved(dev, ttnn, arms, run_bmm, reps=args.reps, calls=args.calls)
            emit(f"{label}_summary", **res)

        ttnn.deallocate(a_l1)
        ttnn.deallocate(b_dr)

        # --- permute_back_pk (bfp8 L1 -> bfp8 L1) ---
        x_l1 = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, device=dev,
                               memory_config=ttnn.L1_MEMORY_CONFIG)
        y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev,
                                              ttnn.L1_MEMORY_CONFIG)
        pb_arms = [
            ("pb_def_wg4",   0, 4, 0, 1),
            ("pb_wg1",       0, 1, 0, 1),
            ("pb_wg2",       0, 2, 0, 1),
            ("pb_wg8",       0, 8, 0, 1),
            ("pb_rr1_wg4",   0, 4, 1, 1),
            ("pb_abl_no_rd", 1, 4, 0, 1),
            ("pb_abl_no_tz", 2, 1, 0, 1),
            ("pb_abl_no_wr", 4, 1, 0, 1),
            ("pb_abl_no_tr", 8, 1, 0, 1),
        ]

        def run_pb(spec):
            _, abl, wg, rr, ord_ = spec
            PB.ABL, PB.WG, PB.RR, PB.ORD = abl, wg, rr, ord_
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(args.calls):
                PB.permute_back_pk(x_l1, y_l1, grid)
                if i == args.calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            return (time.perf_counter_ns() - t0) / (1e6 * args.calls), clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, pb_arms, run_pb, reps=args.reps, calls=args.calls)
        emit("pb_summary", **res)
        PB.ABL, PB.WG, PB.RR, PB.ORD = 0, None, 0, 1
        ttnn.deallocate(x_l1)

        # --- T2 (trimul_tail_res fused_tail_ln, y bfp8 L1, g DRAM, z DRAM, T2_MCAST, T2_ZW) ---
        g_t = (torch.randn((1, N, N, C), generator=rng) * 0.5).bfloat16()
        z_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
        wp_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
        lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
        lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()
        put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
        g_dr, z_base, wp, lw, lb = put(g_t), put(z_t), put(wp_t), put(lw_t), put(lb_t)
        ckc = T._mm_generic.ckc_args(cfg)
        y_l1_4d = y_l1
        t2_arms = [
            ("t2_default_zw",    0, True,  0),
            ("t2_no_zw",         0, False, 0),
            ("t2_psig1_zw",      0, True,  1),
            ("t2_abl_no_ln_1",   1, True,  0),
            ("t2_abl_no_mm_2",   2, True,  0),
            ("t2_abl_no_epi_8",  8, True,  0),
            ("t2_abl_no_sig_16",16, True,  0),
            ("t2_abl_dram_11",  11, True,  0),
            ("t2_abl_no_wr_32", 32, True,  0),
            ("t2_abl_no_rd_64", 64, False, 0),
            ("t2_abl_comp_96",  96, False, 0),
            ("t2_abl_floor_107",107, False, 0),
        ]

        def run_t2(spec):
            _, abl, zw, psig = spec
            TT.T2_ABL = abl
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else {(10, 10)}
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            zs = [ttnn.clone(z_base) for _ in range(args.calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, z in enumerate(zs):
                r = TT.fused_tail_ln(y_l1_4d, lw, lb, wp, g_dr, z, ckc, grid)
                assert r is not None, f"T2 declined {spec}"
                if i == args.calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
            for z in zs:
                ttnn.deallocate(z)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, t2_arms, run_t2, reps=args.reps, calls=args.calls)
        emit("t2_summary", **res)
        TT.T2_ABL, TT.T2_ZW, TT.T2_ZW_KEYS, TT.T2_PSIG, TT.T2_PSIG_FIRST = 0, False, {(10, 10), (4, 4)}, 0, False
        for t in (y_l1, g_dr, z_base, wp, lw, lb):
            ttnn.deallocate(t)


def probe_isolate_t1(dev, torch, ttnn, T, boltz2, args):
    """Isolate T1 DM sub-stages (ABL|15) and Compute sub-stages (ABL|112) cleanly."""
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

        def call_raw(abl, wfl=0, ln_blk=1, zpre=2):
            TT.T1_ABL, TT.T1_WFL, TT.T1_LN_BLK, TT.T1_ZPRE = abl, wfl, ln_blk, zpre
            TT.T1_PSIG_FIRST, TT.T1_L1_OUTPUT = True, "a"
            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            key = ("iso_t1", abl, wfl, ln_blk, zpre)
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo, outs, grid, ckc, m, 1e-5,
                    4, 32, False, 0, 0, None, True, True, False, False, (0, 8, 0, 4), None, False)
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
            ("real_0",          0, 0, 1, 2),
            # DM sub-stages (compute skipped: |15)
            ("dm_all_15",      15, 0, 1, 2),
            ("dm_all_wfl1",    15, 1, 1, 2),
            ("dm_all_wfl_zp4", 15, 1, 1, 4),
            ("dm_no_zrd_31",   31, 0, 1, 2),
            ("dm_no_gath_47",  47, 0, 1, 2),
            ("dm_no_wr_79",    79, 0, 1, 2),
            ("dm_zrd_only",   111, 0, 1, 2),
            ("dm_gath_only",   95, 0, 1, 2),
            ("dm_wr_only",     63, 0, 1, 2),
            ("dm_wr_wfl1",     63, 1, 1, 2),
            # Compute sub-stages (DM skipped: |112)
            ("cp_all_112",    112, 0, 1, 2),
            ("cp_lnblk4",     112, 0, 4, 2),
            ("cp_no_ln",      113, 0, 1, 2),
            ("cp_no_gout",    114, 0, 1, 2),
            ("cp_no_abmm",    116, 0, 1, 2),
            ("cp_no_gate",    120, 0, 1, 2),
            ("cp_no_sig",     624, 0, 1, 2),
            ("cp_no_lngb",    240, 0, 1, 2),
            ("cp_no_lnst",   1136, 0, 1, 2),
            ("floor_127",     127, 0, 1, 2),
        ]

        def run_one(spec):
            _, abl, wfl, lb, zp = spec
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(args.calls):
                oa, ob, og = call_raw(abl, wfl, lb, zp)
                if i == args.calls // 2:
                    clock = clk()
                for t in (oa, ob, og):
                    ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
            return (time.perf_counter_ns() - t0) / (1e6 * args.calls), clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, arms, run_one, reps=args.reps, calls=args.calls)
        emit("t1_iso", **res)
        TT.T1_ABL, TT.T1_WFL, TT.T1_LN_BLK, TT.T1_ZPRE, TT.T1_L1_OUTPUT = 0, 0, 1, 2, "auto"
        for t in (wpT, wgT):
            ttnn.deallocate(t)
    for t in (base, m):
        ttnn.deallocate(t)


def probe_isolate_t2(dev, torch, ttnn, T, boltz2, args):
    """Isolate T2 compute sub-stages (T2_ABL|96) and print active _t2_block."""
    from tt_bio import trimul_tail as TT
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
    emit("t2_block_cfg", block_4_4=TT._t2_block(4, 4))
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)
        arms = [
            ("real_zw",        0, True,  0),
            ("real_psig_zw",   0, True,  1),
            ("dram_only_11",  11, True,  0),
            ("cp_all_96",     96, False, 0),
            ("cp_psig_96",    96, False, 1),
            ("cp_no_ln_97",   97, False, 0),
            ("cp_no_mm_98",   98, False, 0),
            ("cp_no_epi_104",104, False, 0),
            ("cp_no_sig_112",112, False, 0),
            ("cp_epi_only",   99, False, 0),
            ("cp_mm_only",   105, False, 0),
            ("cp_ln_only",   106, False, 0),
            ("floor_107",    107, False, 0),
        ]

        def run_one(spec):
            _, abl, zw, psig = spec
            TT.T2_ABL = abl
            TT.T2_ZW = zw
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)} if zw else {(10, 10)}
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = bool(psig)
            zs = [ttnn.clone(z_base) for _ in range(args.calls)]
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i, z in enumerate(zs):
                r = TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, grid)
                assert r is not None
                if i == args.calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
            for z in zs:
                ttnn.deallocate(z)
            return ms, clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, arms, run_one, reps=args.reps, calls=args.calls)
        emit("t2_iso", **res)
        TT.T2_ABL, TT.T2_ZW, TT.T2_ZW_KEYS, TT.T2_PSIG, TT.T2_PSIG_FIRST = 0, False, {(10, 10), (4, 4)}, 0, False
    for t in (y_l1, g_dr, z_base, wp, lw, lb):
        ttnn.deallocate(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--calls", type=int, default=12)
    ap.add_argument("--only", default="all", choices=["all", "module", "t1", "rest", "iso_t1", "iso_t2"])
    args = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, tenstorrent as T
    dev = T.get_device()
    emit("start", grid=tuple(T.COMPUTE_GRID_MAIN), mhz=clk(), load=round(os.getloadavg()[0], 2))
    if args.only in ("all", "module"):
        probe_module(dev, torch, ttnn, T, boltz2, args)
    if args.only in ("all", "t1"):
        probe_t1(dev, torch, ttnn, T, boltz2, args)
    if args.only in ("all", "rest"):
        probe_bmm_pb_t2(dev, torch, ttnn, T, boltz2, args)
    if args.only == "iso_t1":
        probe_isolate_t1(dev, torch, ttnn, T, boltz2, args)
    if args.only == "iso_t2":
        probe_isolate_t2(dev, torch, ttnn, T, boltz2, args)
    emit("done", mhz=clk(), load=round(os.getloadavg()[0], 2))


if __name__ == "__main__":
    main()
