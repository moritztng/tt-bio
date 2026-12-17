#!/usr/bin/env python3
"""Op-level Boltz-2 trunk batching probe (B=1 vs B=2, B=4, B=8) on Blackhole.

Measures every Pairformer / MSA trunk op at S=512, c_z=128, c_s=384 under Boltz-2's
exact BH_LEVERS_NORMAL stack on origin/main, separating:
  1. Production B=1 (with all current Blackhole L1 placements active)
  2. DRAM B=1 (control without L1 operand residency)
  3. Batched B=2 and B=4 (testing L1 fit empirically and measuring DRAM-vs-DRAM & vs prod B=1)
  4. Single-track APB + Transition(s) at B=1, 2, 4, 8 (full L1 residency kept)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
from pathlib import Path

import torch
import ttnn

from tt_bio import (
    bmm_res,
    boltz2,
    mm_generic,
    pair_ln,
    pair_swiglu_ws,
    permute_back_pk,
    tenstorrent as tt,
    triatt_ln,
    triatt_sdpa_tail,
    trimul_tail,
)


class AiclkSampler:
    def __init__(self, chip_id: int, interval_s: float = 0.05):
        self.path = Path(f"/sys/class/tenstorrent/tenstorrent!{chip_id}/tt_aiclk")
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def _run(self):
        while not self._stop.is_set():
            try:
                v = int(self.path.read_text().strip())
                self.samples.append(v)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self.samples = []
        self._stop.clear()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=1.0)

    def summary(self) -> dict:
        if not self.samples:
            return {"n": 0, "min": 0, "med": 0, "max": 0}
        return {
            "n": len(self.samples),
            "min": min(self.samples),
            "med": int(statistics.median(self.samples)),
            "max": max(self.samples),
        }


def time_interleaved(device, chip_id: int, arms: list[tuple[str, int, callable]],
                     warmup: int = 3, iters: int = 10, rounds: int = 3) -> dict[str, dict]:
    """Run arms interleaved (A,B,C...; ...; C,B,A) with sync + in-run AICLK polling."""
    for name, _, fn in arms:
        for _ in range(warmup):
            fn()
        ttnn.synchronize_device(device)

    per_arm_ms: dict[str, list[float]] = {name: [] for name, _, _ in arms}
    per_arm_clks: dict[str, list[int]] = {name: [] for name, _, _ in arms}
    for r in range(rounds):
        order = arms if (r % 2 == 0) else list(reversed(arms))
        for name, batch, fn in order:
            ttnn.synchronize_device(device)
            with AiclkSampler(chip_id) as clk:
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                ttnn.synchronize_device(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
            per_arm_ms[name].append(dt_ms)
            per_arm_clks[name].extend(clk.samples)

    out = {}
    for name, batch, _ in arms:
        med_call = statistics.median(per_arm_ms[name])
        clks = per_arm_clks[name]
        out[name] = {
            "batch": batch,
            "ms_per_call": round(med_call, 4),
            "ms_per_fold_call": round(med_call / batch, 4),
            "round_ms_per_call": [round(x, 4) for x in per_arm_ms[name]],
            "aiclk_n": len(clks),
            "aiclk_min": min(clks) if clks else 0,
            "aiclk_med": int(statistics.median(clks)) if clks else 0,
            "aiclk_max": max(clks) if clks else 0,
        }
    return out


def mk_tt(shape, device, dtype=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = (torch.randn(shape, generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def mk_vec(c, device, val=1.0):
    t = torch.full((1, c), val, dtype=torch.bfloat16)
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def probe_trimul_t1(device, chip_id, ckc_args, grid):
    S, C = 512, 128
    ln_w, ln_b = mk_vec(C, device, 1.0), mk_vec(C, device, 0.0)
    wpT = mk_tt((2 * C, C), device, seed=1)
    wgT = mk_tt((2 * C, C), device, seed=2)
    wgo = mk_tt((C, C), device, seed=3)
    xs = {b: mk_tt((b, S, S, C), device, seed=10 + b) for b in (1, 2, 4)}

    # Empirically test L1 fit at B=2
    l1_b2_status = "unknown"
    prev_l1 = trimul_tail.T1_L1_OUTPUT
    try:
        trimul_tail.T1_L1_OUTPUT = "a"
        res = trimul_tail.fused_in_ln(xs[2], ln_w, ln_b, wpT, wgT, wgo, ckc_args, grid)
        if res is None:
            l1_b2_status = "declined_none"
        else:
            l1_b2_status = f"ran_mem={res[0].memory_config().buffer_type}"
            for t in res:
                ttnn.deallocate(t)
    except Exception as exc:
        l1_b2_status = f"error:{type(exc).__name__}:{str(exc)[:140]}"
    finally:
        trimul_tail.T1_L1_OUTPUT = prev_l1

    def run_t1(b: int, l1_mode: str):
        prev = trimul_tail.T1_L1_OUTPUT
        trimul_tail.T1_L1_OUTPUT = l1_mode
        try:
            outs = trimul_tail.fused_in_ln(xs[b], ln_w, ln_b, wpT, wgT, wgo, ckc_args, grid)
            assert outs is not None, f"T1 declined b={b} l1={l1_mode}"
            for t in outs:
                ttnn.deallocate(t)
        finally:
            trimul_tail.T1_L1_OUTPUT = prev

    res = time_interleaved(device, chip_id, [
        ("b1_prod_l1a", 1, lambda: run_t1(1, "auto")),
        ("b1_dram", 1, lambda: run_t1(1, "")),
        ("b2_dram", 2, lambda: run_t1(2, "")),
        ("b4_dram", 4, lambda: run_t1(4, "")),
    ])
    for t in [ln_w, ln_b, wpT, wgT, wgo, *xs.values()]:
        ttnn.deallocate(t)
    return {"calls_per_fold": 544, "l1_b2_probe": l1_b2_status, "arms": res}


def probe_bmm_res(device, chip_id, bres_ckc):
    S, C = 512, 128
    # [B, C, S, S] BMM is mathematically identical to [1, B*C, S, S] BMM.
    a1_l1 = mk_tt((1, C, S, S), device, mc=ttnn.L1_MEMORY_CONFIG, seed=20)
    a1_dr = mk_tt((1, C, S, S), device, mc=ttnn.DRAM_MEMORY_CONFIG, seed=20)
    b1_dr = mk_tt((1, C, S, S), device, mc=ttnn.DRAM_MEMORY_CONFIG, seed=21)
    a2_dr = mk_tt((1, 2 * C, S, S), device, mc=ttnn.DRAM_MEMORY_CONFIG, seed=22)
    b2_dr = mk_tt((1, 2 * C, S, S), device, mc=ttnn.DRAM_MEMORY_CONFIG, seed=23)
    a4_dr = mk_tt((1, 4 * C, S, S), device, mc=ttnn.DRAM_MEMORY_CONFIG, seed=24)
    b4_dr = mk_tt((1, 4 * C, S, S), device, mc=ttnn.DRAM_MEMORY_CONFIG, seed=25)

    # Check if B=2 out in L1 bfp8 (596 KB/core) fits beside res_a CBs
    out_l1_b2_status = "unknown"
    try:
        # Allocate b1_dr-like only; free a1_l1 temporarily to measure clean L1 for B=2
        ttnn.deallocate(a1_l1)
        a1_l1 = None
        live_free = tt._triatt_qkv._free_l1(device)
        out_share = tt._l1_bank_share(a2_dr.shape, 1) // 1024 * 1088
        y = bmm_res.matmul(
            a2_dr, b2_dr, compute_kernel_config=bres_ckc,
            transpose_a=False, transpose_b=True,
            budget=live_free - out_share, depth=2,
            tail_split=2, tail_n_split=4, l1_rot=True,
            res_a=True, a_chunk_rows=4, a_pace=4, b_pace=0,
            out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        if y is None:
            out_l1_b2_status = f"declined_none (free={live_free} out_share={out_share})"
        else:
            out_l1_b2_status = f"fit_l1 (free={live_free} out_share={out_share})"
            ttnn.deallocate(y)
    except Exception as exc:
        out_l1_b2_status = f"error:{type(exc).__name__}:{str(exc)[:140]}"
    finally:
        if a1_l1 is None:
            a1_l1 = mk_tt((1, C, S, S), device, mc=ttnn.L1_MEMORY_CONFIG, seed=20)

    def run_bmm(a, b, ta, tb, out_mc, res_a=True, use_l1_a=False):
        live_free = tt._triatt_qkv._free_l1(device)
        out_share = tt._l1_bank_share(a.shape, 1) // 1024 * 1088 if out_mc == ttnn.L1_MEMORY_CONFIG else 0
        # If testing DRAM a while a1_l1 is alive, budget against clean L1 would be higher;
        # we release a1_l1 during DRAM-only legs or pass full budget when L1 is free.
        bud = (live_free - out_share) if (use_l1_a or out_mc == ttnn.L1_MEMORY_CONFIG) else bmm_res.L1_BUDGET
        y = bmm_res.matmul(
            a, b, compute_kernel_config=bres_ckc,
            transpose_a=ta, transpose_b=tb,
            budget=bud, depth=2,
            tail_split=2, tail_n_split=4, l1_rot=True,
            res_a=res_a, a_chunk_rows=4,
            a_pace=0 if ta else 4,
            ag_raw=2 if ta else None,
            b_pace=8 if ta else 0,
            out_dtype=ttnn.bfloat8_b, out_memory_config=out_mc,
        )
        assert y is not None, f"bmm_res declined shape={a.shape} ta={ta} tb={tb} out_mc={out_mc} res_a={res_a}"
        ttnn.deallocate(y)

    # Group 1: prod B=1 (L1 a + L1 x) vs B=1 DRAM
    res_out_l1 = time_interleaved(device, chip_id, [
        ("b1_prod_l1a_l1x", 1, lambda: run_bmm(a1_l1, b1_dr, False, True, ttnn.L1_MEMORY_CONFIG, True, True)),
        ("b1_dram_resa", 1, lambda: run_bmm(a1_dr, b1_dr, False, True, ttnn.DRAM_MEMORY_CONFIG, True, False)),
    ])
    res_in_l1 = time_interleaved(device, chip_id, [
        ("b1_prod_l1a_l1x", 1, lambda: run_bmm(a1_l1, b1_dr, True, False, ttnn.L1_MEMORY_CONFIG, True, True)),
        ("b1_dram_resa", 1, lambda: run_bmm(a1_dr, b1_dr, True, False, ttnn.DRAM_MEMORY_CONFIG, True, False)),
    ])
    # Free B=1 L1 tensor so B=2/B=4 DRAM runs on 100% clean L1
    ttnn.deallocate(a1_l1)

    res_out = dict(res_out_l1)
    res_out.update(time_interleaved(device, chip_id, [
        ("b1_dram_clean", 1, lambda: run_bmm(a1_dr, b1_dr, False, True, ttnn.DRAM_MEMORY_CONFIG, True, False)),
        ("b2_dram_resa", 2, lambda: run_bmm(a2_dr, b2_dr, False, True, ttnn.DRAM_MEMORY_CONFIG, True, False)),
        ("b4_dram_resa", 4, lambda: run_bmm(a4_dr, b4_dr, False, True, ttnn.DRAM_MEMORY_CONFIG, True, False)),
    ]))
    res_in = dict(res_in_l1)
    res_in.update(time_interleaved(device, chip_id, [
        ("b1_dram_clean", 1, lambda: run_bmm(a1_dr, b1_dr, True, False, ttnn.DRAM_MEMORY_CONFIG, True, False)),
        ("b2_dram_resa", 2, lambda: run_bmm(a2_dr, b2_dr, True, False, ttnn.DRAM_MEMORY_CONFIG, True, False)),
        ("b4_dram_resa", 4, lambda: run_bmm(a4_dr, b4_dr, True, False, ttnn.DRAM_MEMORY_CONFIG, True, False)),
    ]))

    res_b2_l1x = {}
    if out_l1_b2_status.startswith("fit_l1"):
        res_b2_l1x = time_interleaved(device, chip_id, [
            ("b2_dramA_l1x_out", 2, lambda: run_bmm(a2_dr, b2_dr, False, True, ttnn.L1_MEMORY_CONFIG, True, False)),
            ("b2_dramA_l1x_in", 2, lambda: run_bmm(a2_dr, b2_dr, True, False, ttnn.L1_MEMORY_CONFIG, True, False)),
        ])

    for t in [a1_dr, b1_dr, a2_dr, b2_dr, a4_dr, b4_dr]:
        ttnn.deallocate(t)
    return {
        "calls_per_fold": 544,
        "out_l1_b2_probe": out_l1_b2_status,
        "outgoing_272": res_out,
        "incoming_272": res_in,
        "b2_l1x": res_b2_l1x,
    }


def probe_permute_back(device, chip_id, grid):
    S, C = 512, 128
    x1_l1 = mk_tt((1, C, S, S), device, dtype=ttnn.bfloat8_b, mc=ttnn.L1_MEMORY_CONFIG, seed=30)
    y1_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG)
    x1_dr = mk_tt((1, C, S, S), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=30)
    y1_dr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    x2_dr = mk_tt((2, C, S, S), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=31)
    y2_dr = ttnn.allocate_tensor_on_device(ttnn.Shape([2, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    x4_dr = mk_tt((4, C, S, S), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=32)
    y4_dr = ttnn.allocate_tensor_on_device(ttnn.Shape([4, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)

    res = time_interleaved(device, chip_id, [
        ("b1_prod_l1_to_l1", 1, lambda: permute_back_pk.permute_back_pk(x1_l1, y1_l1, grid)),
        ("b1_dram_to_dram", 1, lambda: permute_back_pk.permute_back_pk(x1_dr, y1_dr, grid)),
    ])
    ttnn.deallocate(x1_l1)
    ttnn.deallocate(y1_l1)
    res.update(time_interleaved(device, chip_id, [
        ("b1_dram_clean", 1, lambda: permute_back_pk.permute_back_pk(x1_dr, y1_dr, grid)),
        ("b2_dram_to_dram", 2, lambda: permute_back_pk.permute_back_pk(x2_dr, y2_dr, grid)),
        ("b4_dram_to_dram", 4, lambda: permute_back_pk.permute_back_pk(x4_dr, y4_dr, grid)),
    ]))

    # Test B=2 DRAM->L1 and L1->L1 fit
    b2_l1_arms = {}
    b2_l1_probe = "unknown"
    try:
        y2_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([2, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG)
        permute_back_pk.permute_back_pk(x2_dr, y2_l1, grid)
        ttnn.synchronize_device(device)
        b2_l1_probe = "dram_to_l1_ok"
        b2_l1_arms = time_interleaved(device, chip_id, [
            ("b2_dram_to_l1", 2, lambda: permute_back_pk.permute_back_pk(x2_dr, y2_l1, grid)),
        ])
        ttnn.deallocate(y2_l1)
    except Exception as exc:
        b2_l1_probe = f"error:{type(exc).__name__}:{str(exc)[:140]}"

    for t in [x1_dr, y1_dr, x2_dr, y2_dr, x4_dr, y4_dr]:
        ttnn.deallocate(t)
    return {"calls_per_fold": 544, "b2_l1_probe": b2_l1_probe, "arms": res, "b2_l1_arms": b2_l1_arms}


def probe_trimul_t2(device, chip_id, ckc_args, grid):
    S, C = 512, 128
    ln_w, ln_b = mk_vec(C, device, 1.0), mk_vec(C, device, 0.0)
    wp = mk_tt((C, C), device, seed=40)
    x1_l1 = mk_tt((1, S, S, C), device, dtype=ttnn.bfloat8_b, mc=ttnn.L1_MEMORY_CONFIG, seed=41)
    x1_dr = mk_tt((1, S, S, C), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=41)
    g1 = mk_tt((1, S, S, C), device, seed=42)
    r1 = mk_tt((1, S, S, C), device, seed=43)
    x2_dr = mk_tt((2, S, S, C), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=44)
    g2 = mk_tt((2, S, S, C), device, seed=45)
    r2 = mk_tt((2, S, S, C), device, seed=46)
    x4_dr = mk_tt((4, S, S, C), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=47)
    g4 = mk_tt((4, S, S, C), device, seed=48)
    r4 = mk_tt((4, S, S, C), device, seed=49)

    def run_t2(x, g, r):
        out = trimul_tail.fused_tail_ln(x, ln_w, ln_b, wp, g, r, ckc_args, grid)
        assert out is not None, f"T2 declined shape={x.shape} mc={x.memory_config()}"

    res = time_interleaved(device, chip_id, [
        ("b1_prod_l1y", 1, lambda: run_t2(x1_l1, g1, r1)),
        ("b1_dram_y", 1, lambda: run_t2(x1_dr, g1, r1)),
    ])
    ttnn.deallocate(x1_l1)
    res.update(time_interleaved(device, chip_id, [
        ("b1_dram_clean", 1, lambda: run_t2(x1_dr, g1, r1)),
        ("b2_dram_y", 2, lambda: run_t2(x2_dr, g2, r2)),
        ("b4_dram_y", 4, lambda: run_t2(x4_dr, g4, r4)),
    ]))

    # Test B=2 L1 y (596 KB/core)
    b2_l1_probe = "unknown"
    b2_l1_arms = {}
    try:
        x2_l1 = mk_tt((2, S, S, C), device, dtype=ttnn.bfloat8_b, mc=ttnn.L1_MEMORY_CONFIG, seed=44)
        out = trimul_tail.fused_tail_ln(x2_l1, ln_w, ln_b, wp, g2, r2, ckc_args, grid)
        if out is None:
            b2_l1_probe = "declined_none"
        else:
            ttnn.synchronize_device(device)
            b2_l1_probe = "fit_l1"
            b2_l1_arms = time_interleaved(device, chip_id, [
                ("b2_l1y", 2, lambda: run_t2(x2_l1, g2, r2)),
            ])
        ttnn.deallocate(x2_l1)
    except Exception as exc:
        b2_l1_probe = f"error:{type(exc).__name__}:{str(exc)[:140]}"

    for t in [ln_w, ln_b, wp, x1_dr, g1, r1, x2_dr, g2, r2, x4_dr, g4, r4]:
        ttnn.deallocate(t)
    return {"calls_per_fold": 544, "b2_l1_probe": b2_l1_probe, "arms": res, "b2_l1_arms": b2_l1_arms}


def probe_triatt_ln(device, chip_id, ckc_args, grid):
    S, C, H, D = 512, 128, 4, 32
    ln_w, ln_b = mk_vec(C, device, 1.0), mk_vec(C, device, 0.0)
    w = mk_tt((C, 4 * H * D + 32), device, seed=50)
    x1 = mk_tt((S, S, C), device, seed=51)
    x2 = mk_tt((2 * S, S, C), device, seed=52)
    x4 = mk_tt((4 * S, S, C), device, seed=53)

    def run_tln(x, l1_outs, bias_heads):
        res = triatt_ln.ln_qkvgb_heads(
            x, ln_w, ln_b, w, ckc_args, H, D, H, grid,
            pitch=True, bias_heads=bias_heads, l1_outs=l1_outs,
        )
        assert res is not None, f"triatt_ln declined x={x.shape} l1={l1_outs} bh={bias_heads}"
        (q, k, v), g, b = res
        for t in (q, k, v, g, b):
            ttnn.deallocate(t)

    # Probe B=2 L1 fit
    b2_l1_probe = {}
    for lo in ("qgb", "q", "b"):
        try:
            r = triatt_ln.ln_qkvgb_heads(x2, ln_w, ln_b, w, ckc_args, H, D, H, grid,
                                         pitch=True, bias_heads=False, l1_outs=lo)
            if r is None:
                b2_l1_probe[lo] = "declined_none"
            else:
                (q, k, v), g, b = r
                b2_l1_probe[lo] = f"ok:q={q.memory_config().buffer_type},g={g.memory_config().buffer_type},b={b.memory_config().buffer_type}"
                for t in (q, k, v, g, b):
                    ttnn.deallocate(t)
        except Exception as exc:
            b2_l1_probe[lo] = f"error:{type(exc).__name__}:{str(exc)[:100]}"

    res = time_interleaved(device, chip_id, [
        ("b1_prod_l1qgb_hm", 1, lambda: run_tln(x1, "qgb", True)),
        ("b1_dram_hm", 1, lambda: run_tln(x1, "", True)),
        ("b1_dram_nohm", 1, lambda: run_tln(x1, "", False)),
        ("b2_dram_nohm", 2, lambda: run_tln(x2, "", False)),
        ("b4_dram_nohm", 4, lambda: run_tln(x4, "", False)),
    ])
    for t in [ln_w, ln_b, w, x1, x2, x4]:
        ttnn.deallocate(t)
    return {"calls_per_fold": 544, "b2_l1_probe": b2_l1_probe, "arms": res}


def probe_triatt_sdpa_tail(device, chip_id):
    S, C, H, D = 512, 128, 4, 32
    scale = D ** -0.5
    wo = mk_tt((C, C), device, seed=60)
    # Production L1 qgb sets hp=0 (L1_NO_HP=True), so q/k/v/g are [S, H, S, D], rows=None.
    q1_l1 = mk_tt((S, H, S, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.L1_MEMORY_CONFIG, seed=61)
    g1_l1 = mk_tt((S, H, S, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.L1_MEMORY_CONFIG, seed=62)
    m1_l1 = mk_tt((1, H, S, S), device, dtype=ttnn.bfloat8_b, mc=ttnn.L1_MEMORY_CONFIG, seed=63)
    k1_dr_unp = mk_tt((S, H, S, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=64)
    v1_dr_unp = mk_tt((S, H, S, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=65)
    # DRAM path sets hp=1, so q/k/v/g are [B_attn, H, S+32, D], rows=S.
    k1_dr = mk_tt((S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=64)
    v1_dr = mk_tt((S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=65)
    q1_dr = mk_tt((S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=61)
    g1_dr = mk_tt((S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=62)
    m1_dr = mk_tt((1, H, S, S), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=63)
    z1_in = mk_tt((1, S, S, C), device, seed=66)
    z1_out = mk_tt((1, S, S, C), device, seed=67)

    # B=2 optimistic 1-mask upper bound (B_attn=1024, shared mask)
    q2_dr = mk_tt((2 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=71)
    k2_dr = mk_tt((2 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=72)
    v2_dr = mk_tt((2 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=73)
    g2_dr = mk_tt((2 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=74)
    z2_in = mk_tt((1, 2 * S, S, C), device, seed=75)

    def run_sdpa(q, k, v, m, g, zin, zout, rows, out_t):
        out = triatt_sdpa_tail.sdpa_tail(q, k, v, m, g, wo, zin, zout, scale, rows=rows, out_t=out_t)
        assert out is not None, f"sdpa_tail declined q={q.shape} out_t={out_t}"

    # Group 1: B=1 prod (L1 qgb) vs B=1 DRAM
    res_plain = time_interleaved(device, chip_id, [
        ("b1_prod_l1qgb_outt1", 1, lambda: run_sdpa(q1_l1, k1_dr_unp, v1_dr_unp, m1_l1, g1_l1, z1_in, z1_out, None, True)),
        ("b1_prod_l1qgb_outt0", 1, lambda: run_sdpa(q1_l1, k1_dr_unp, v1_dr_unp, m1_l1, g1_l1, z1_in, z1_in, None, False)),
        ("b1_dram_outt1", 1, lambda: run_sdpa(q1_dr, k1_dr, v1_dr, m1_dr, g1_dr, z1_in, z1_out, S, True)),
        ("b1_dram_outt0", 1, lambda: run_sdpa(q1_dr, k1_dr, v1_dr, m1_dr, g1_dr, z1_in, z1_in, S, False)),
    ])
    # Free B=1 L1 q/g so B=2/B=4 DRAM runs on 100% clean L1 (keep m1_l1 = 17 KB/core to test L1-mask B=2 too)
    ttnn.deallocate(q1_l1)
    ttnn.deallocate(g1_l1)
    ttnn.deallocate(k1_dr_unp)
    ttnn.deallocate(v1_dr_unp)
    q4_dr = mk_tt((4 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=76)
    k4_dr = mk_tt((4 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=77)
    v4_dr = mk_tt((4 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=78)
    g4_dr = mk_tt((4 * S, H, S + 32, D), device, dtype=ttnn.bfloat8_b, mc=ttnn.DRAM_MEMORY_CONFIG, seed=79)
    z4_in = mk_tt((1, 4 * S, S, C), device, seed=80)

    res_plain.update(time_interleaved(device, chip_id, [
        ("b1_dram_clean_outt0", 1, lambda: run_sdpa(q1_dr, k1_dr, v1_dr, m1_dr, g1_dr, z1_in, z1_in, S, False)),
        ("b2_dram_1mask_outt0", 2, lambda: run_sdpa(q2_dr, k2_dr, v2_dr, m1_dr, g2_dr, z2_in, z2_in, S, False)),
        ("b2_l1mask_1mask_outt0", 2, lambda: run_sdpa(q2_dr, k2_dr, v2_dr, m1_l1, g2_dr, z2_in, z2_in, S, False)),
        ("b4_dram_1mask_outt0", 4, lambda: run_sdpa(q4_dr, k4_dr, v4_dr, m1_dr, g4_dr, z4_in, z4_in, S, False)),
    ]))
    for t in [wo, m1_l1, k1_dr, v1_dr, q1_dr, g1_dr, m1_dr, z1_in, z1_out,
              q2_dr, k2_dr, v2_dr, g2_dr, z2_in, q4_dr, k4_dr, v4_dr, g4_dr, z4_in]:
        ttnn.deallocate(t)
    return {"calls_per_fold": 544, "arms": res_plain}


def probe_pair_transition(device, chip_id, ckc, grid):
    S, C, H = 512, 128, 512
    ln_w, ln_b = mk_vec(C, device, 1.0), mk_vec(C, device, 0.0)
    g = torch.Generator().manual_seed(80)
    w1 = (torch.randn((C, H), generator=g) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn((C, H), generator=g) * 0.05).to(torch.bfloat16)
    w3 = (torch.randn((H, C), generator=g) * 0.05).to(torch.bfloat16)
    parts = pair_swiglu_ws.weights(w1, w2, w3, device, dtype=ttnn.bfloat8_b)
    xs = {b: mk_tt((b, S, S, C), device, seed=81 + b) for b in (1, 2, 4)}

    # Check if B=2 pair_ln L1 fits
    b2_ln_l1 = "unknown"
    t_test = pair_ln.pair_ln(xs[2], ln_w, ln_b, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
    if t_test is None:
        b2_ln_l1 = "declined_none (exceeds L1 budget)"
    else:
        b2_ln_l1 = f"allocated:{t_test.memory_config().buffer_type}"
        ttnn.deallocate(t_test)

    def run_trans(b: int, force_dram: bool):
        prev = tt.WS_LN_L1
        tt.WS_LN_L1 = not force_dram
        try:
            out = tt.ws_swiglu(xs[b], ln_w, ln_b, ckc, parts, resid=xs[b])
            assert out is not None, f"ws_swiglu declined b={b}"
        finally:
            tt.WS_LN_L1 = prev

    res_total = time_interleaved(device, chip_id, [
        ("b1_prod_l1norm", 1, lambda: run_trans(1, False)),
        ("b1_dram_norm", 1, lambda: run_trans(1, True)),
        ("b2_dram_norm", 2, lambda: run_trans(2, True)),
        ("b4_dram_norm", 4, lambda: run_trans(4, True)),
    ])

    # Also measure pair_ln standalone DRAM->DRAM (B=1,2,4) & DRAM->L1 (B=1)
    def run_ln(b: int, mc):
        y = pair_ln.pair_ln(xs[b], ln_w, ln_b, grid, memory_config=mc)
        assert y is not None
        ttnn.deallocate(y)

    res_ln = time_interleaved(device, chip_id, [
        ("b1_prod_l1", 1, lambda: run_ln(1, ttnn.L1_MEMORY_CONFIG)),
        ("b1_dram", 1, lambda: run_ln(1, ttnn.DRAM_MEMORY_CONFIG)),
        ("b2_dram", 2, lambda: run_ln(2, ttnn.DRAM_MEMORY_CONFIG)),
        ("b4_dram", 4, lambda: run_ln(4, ttnn.DRAM_MEMORY_CONFIG)),
    ])

    for t in [ln_w, ln_b, *xs.values()]:
        ttnn.deallocate(t)
    for w12, w3t in parts:
        ttnn.deallocate(w12)
        ttnn.deallocate(w3t)
    return {"calls_per_fold": 272, "b2_ln_l1_probe": b2_ln_l1, "total": res_total, "pair_ln_only": res_ln}


def probe_single_track(device, chip_id, ckc, ckc_args, grid):
    S, CS, CZ, H, D = 512, 384, 128, 16, 24
    g = torch.Generator().manual_seed(90)
    rw = lambda *shp: (torch.randn(shp, generator=g) * 0.05).to(torch.bfloat16)

    # Real AttentionPairBias + Transition(s) modules
    apb_sd = {
        "proj_q.weight": rw(H * D, CS),
        "proj_q.bias": rw(H * D),
        "proj_k.weight": rw(H * D, CS),
        "proj_v.weight": rw(H * D, CS),
        "proj_g.weight": rw(H * D, CS),
        "proj_o.weight": rw(CS, H * D),
        "proj_z.0.weight": torch.ones(CZ, dtype=torch.bfloat16),
        "proj_z.0.bias": torch.zeros(CZ, dtype=torch.bfloat16),
        "proj_z.1.weight": rw(H, CZ),
    }
    apb = tt.AttentionPairBias(D, H, True, False, apb_sd, ckc,
                               scale_pair_bias=True, fp32_softmax=False,
                               accurate_softmax=False, softmax_site="pairformer")
    ts_sd = {
        "norm.weight": torch.ones(CS, dtype=torch.bfloat16),
        "norm.bias": torch.zeros(CS, dtype=torch.bfloat16),
        "fc1.weight": rw(4 * CS, CS),
        "fc2.weight": rw(4 * CS, CS),
        "fc3.weight": rw(CS, 4 * CS),
    }
    ts = tt.Transition(ts_sd, ckc)
    pre_w, pre_b = mk_vec(CS, device, 1.0), mk_vec(CS, device, 0.0)

    ss = {b: mk_tt((b, S, CS), device, seed=100 + b) for b in (1, 2, 4, 8)}
    z1 = mk_tt((1, S, S, CZ), device, seed=120)

    def run_pair_ln_hm_b1():
        y = pair_ln.pair_ln_proj_hm(z1, apb.z_norm_weight, apb.z_norm_bias, apb.z_weight,
                                    ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
        assert y is not None
        ttnn.deallocate(y)

    def run_apb_only(b: int):
        s_in = ss[b]
        s_norm = ttnn.layer_norm(s_in, weight=pre_w, bias=pre_b, epsilon=1e-5,
                                 compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
        upd = apb(s_norm, biases_l1[b], bias_precomputed=True)
        ttnn.deallocate(s_norm)
        out = ttnn.add(s_in, upd)
        ttnn.deallocate(upd)
        ttnn.deallocate(out)

    def run_ts_only(b: int):
        s_in = ss[b]
        upd = ts(s_in)
        out = ttnn.add(s_in, upd)
        ttnn.deallocate(upd)
        ttnn.deallocate(out)

    # Check B=8 L1 bias fit for APB (only B=8 alive in L1, nothing else)
    b8_bias_probe = "unknown"
    b8_l1 = s_norm_8 = upd_8 = None
    try:
        b8_l1 = mk_tt((8, H, S, S), device, mc=ttnn.L1_MEMORY_CONFIG, seed=118)
        s_norm_8 = ttnn.layer_norm(ss[8], weight=pre_w, bias=pre_b, epsilon=1e-5,
                                   compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
        upd_8 = apb(s_norm_8, b8_l1, bias_precomputed=True)
        ttnn.synchronize_device(device)
        b8_bias_probe = f"ok_l1_finite={bool(torch.isfinite(ttnn.to_torch(upd_8)).all())}"
    except Exception as exc:
        b8_bias_probe = f"error:{type(exc).__name__}:{str(exc)[:140]}"
    finally:
        for t in (upd_8, s_norm_8, b8_l1):
            if t is not None:
                ttnn.deallocate(t)

    biases_l1 = {b: mk_tt((b, H, S, S), device, mc=ttnn.L1_MEMORY_CONFIG, seed=110 + b) for b in (1, 2, 4)}
    res_hm = time_interleaved(device, chip_id, [("b1_prod_l1", 1, run_pair_ln_hm_b1)])
    res_apb = time_interleaved(device, chip_id, [
        ("b1_prod_l1", 1, lambda: run_apb_only(1)),
        ("b2_l1", 2, lambda: run_apb_only(2)),
        ("b4_l1", 4, lambda: run_apb_only(4)),
    ])
    res_ts = time_interleaved(device, chip_id, [
        ("b1_prod", 1, lambda: run_ts_only(1)),
        ("b2", 2, lambda: run_ts_only(2)),
        ("b4", 4, lambda: run_ts_only(4)),
        ("b8", 8, lambda: run_ts_only(8)),
    ])

    for t in [pre_w, pre_b, z1, *ss.values(), *biases_l1.values()]:
        ttnn.deallocate(t)
    return {
        "calls_per_fold": 256,
        "b8_bias_l1_probe": b8_bias_probe,
        "pair_ln_hm_b1": res_hm,
        "apb_single_only": res_apb,
        "transition_s_only": res_ts,
    }


def probe_msa_single_seq(device, chip_id, ckc):
    """MSA Transition(m) at single-sequence padded_msa=32, S=512, c_m=64 (16 calls/fold)."""
    S, M, CM = 512, 32, 64
    g = torch.Generator().manual_seed(130)
    rw = lambda *shp: (torch.randn(shp, generator=g) * 0.05).to(torch.bfloat16)
    mt_sd = {
        "norm.weight": torch.ones(CM, dtype=torch.bfloat16),
        "norm.bias": torch.zeros(CM, dtype=torch.bfloat16),
        "fc1.weight": rw(4 * CM, CM),
        "fc2.weight": rw(4 * CM, CM),
        "fc3.weight": rw(CM, 4 * CM),
    }
    mt = tt.Transition(mt_sd, ckc)
    ms = {b: mk_tt((b, M, S, CM), device, seed=131 + b) for b in (1, 2, 4)}

    def run_mt(b: int):
        m_in = ms[b]
        upd = mt(m_in)
        out = ttnn.add(m_in, upd)
        ttnn.deallocate(upd)
        ttnn.deallocate(out)

    res = time_interleaved(device, chip_id, [
        ("b1_prod", 1, lambda: run_mt(1)),
        ("b2", 2, lambda: run_mt(2)),
        ("b4", 4, lambda: run_mt(4)),
    ])
    for t in ms.values():
        ttnn.deallocate(t)
    return {"calls_per_fold": 16, "msa_transition": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chip", type=int, default=int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]))
    args = ap.parse_args()

    device = tt.get_device()
    grid = tuple(tt.COMPUTE_GRID_MAIN)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    ckc_args = mm_generic.ckc_args(ckc)
    bres_ckc = tt._trimul_bres_ckc(ckc)

    results = {
        "chip": args.chip,
        "grid": list(grid),
        "arch": tt.arch_name(),
        "free_l1_start": tt._triatt_qkv._free_l1(device),
        "ops": {},
    }

    with tt.lever_scope(boltz2.BH_LEVERS_NORMAL):
        print("=== 1/7 TriMul T1 ===", flush=True)
        results["ops"]["trimul_t1"] = probe_trimul_t1(device, args.chip, ckc_args, grid)
        print("=== 2/7 TriMul bmm_res ===", flush=True)
        results["ops"]["bmm_res"] = probe_bmm_res(device, args.chip, bres_ckc)
        print("=== 3/7 TriMul permute_back_pk ===", flush=True)
        results["ops"]["permute_back_pk"] = probe_permute_back(device, args.chip, grid)
        print("=== 4/7 TriMul T2 ===", flush=True)
        results["ops"]["trimul_t2"] = probe_trimul_t2(device, args.chip, ckc_args, grid)
        print("=== 5/7 TriAtt LN+QKVGB ===", flush=True)
        results["ops"]["triatt_ln"] = probe_triatt_ln(device, args.chip, ckc_args, grid)
        print("=== 6/7 TriAtt sdpa_tail ===", flush=True)
        results["ops"]["triatt_sdpa_tail"] = probe_triatt_sdpa_tail(device, args.chip)
        print("=== 7/8 Pair Transition + Single Track ===", flush=True)
        results["ops"]["pair_transition"] = probe_pair_transition(device, args.chip, ckc, grid)
        results["ops"]["single_track"] = probe_single_track(device, args.chip, ckc, ckc_args, grid)
        print("=== 8/8 MSA Transition (single-seq) ===", flush=True)
        results["ops"]["msa_single_seq"] = probe_msa_single_seq(device, args.chip, ckc)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}", flush=True)

    # Print crisp summary table
    ops = results["ops"]
    rows = [
        ("TriMul T1", 544, ops["trimul_t1"]["arms"]["b1_prod_l1a"], ops["trimul_t1"]["arms"]["b1_dram"], ops["trimul_t1"]["arms"]["b2_dram"]),
        ("bmm_res out", 272, ops["bmm_res"]["outgoing_272"]["b1_prod_l1a_l1x"], ops["bmm_res"]["outgoing_272"]["b1_dram_resa"], ops["bmm_res"]["outgoing_272"]["b2_dram_resa"]),
        ("bmm_res in", 272, ops["bmm_res"]["incoming_272"]["b1_prod_l1a_l1x"], ops["bmm_res"]["incoming_272"]["b1_dram_resa"], ops["bmm_res"]["incoming_272"]["b2_dram_resa"]),
        ("permute_back", 544, ops["permute_back_pk"]["arms"]["b1_prod_l1_to_l1"], ops["permute_back_pk"]["arms"]["b1_dram_to_dram"], ops["permute_back_pk"]["arms"]["b2_dram_to_dram"]),
        ("TriMul T2", 544, ops["trimul_t2"]["arms"]["b1_prod_l1y"], ops["trimul_t2"]["arms"]["b1_dram_y"], ops["trimul_t2"]["arms"]["b2_dram_y"]),
        ("TriAtt LN", 544, ops["triatt_ln"]["arms"]["b1_prod_l1qgb_hm"], ops["triatt_ln"]["arms"]["b1_dram_nohm"], ops["triatt_ln"]["arms"]["b2_dram_nohm"]),
        ("TriAtt SDPA*", 544, ops["triatt_sdpa_tail"]["arms"]["b1_prod_l1qgb_outt0"], ops["triatt_sdpa_tail"]["arms"]["b1_dram_clean_outt0"], ops["triatt_sdpa_tail"]["arms"]["b2_dram_1mask_outt0"]),
        ("Pair Trans", 272, ops["pair_transition"]["total"]["b1_prod_l1norm"], ops["pair_transition"]["total"]["b1_dram_norm"], ops["pair_transition"]["total"]["b2_dram_norm"]),
        ("APB single", 256, ops["single_track"]["apb_single_only"]["b1_prod_l1"], ops["single_track"]["apb_single_only"]["b1_prod_l1"], ops["single_track"]["apb_single_only"]["b2_l1"]),
        ("Trans(s)", 256, ops["single_track"]["transition_s_only"]["b1_prod"], ops["single_track"]["transition_s_only"]["b1_prod"], ops["single_track"]["transition_s_only"]["b2"]),
        ("MSA Trans", 16, ops["msa_single_seq"]["msa_transition"]["b1_prod"], ops["msa_single_seq"]["msa_transition"]["b1_prod"], ops["msa_single_seq"]["msa_transition"]["b2"]),
    ]
    print("\nOp               |  n  | B=1 prod (ms/f) | B=1 DRAM (ms/f) | B=2 /fold (ms/f) | B2 vs Prod | B2 vs DRAM | AICLK med")
    print("-" * 112)
    tot_prod = tot_dram = tot_b2 = 0.0
    for name, n, p, d, b2 in rows:
        pm = n * p["ms_per_fold_call"]
        dm = n * d["ms_per_fold_call"]
        bm = n * b2["ms_per_fold_call"]
        tot_prod += pm
        tot_dram += dm
        tot_b2 += bm
        dp = (bm - pm) / pm * 100.0
        dd = (bm - dm) / dm * 100.0
        print(f"{name:16s} | {n:3d} | {pm:15.1f} | {dm:15.1f} | {bm:16.1f} | {dp:+9.1f}% | {dd:+9.1f}% | {p['aiclk_med']}/{b2['aiclk_med']}")
    print("-" * 112)
    print(f"{'TOTAL':16s} |     | {tot_prod:15.1f} | {tot_dram:15.1f} | {tot_b2:16.1f} | {(tot_b2-tot_prod)/tot_prod*100:+9.1f}% | {(tot_b2-tot_dram)/tot_dram*100:+9.1f}% |")


if __name__ == "__main__":
    main()
