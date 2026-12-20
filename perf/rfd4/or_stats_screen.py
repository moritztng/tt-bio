#!/usr/bin/env python3
"""Screen OR_STATS_FAST (0/1/2/3), GRAN (4/12), DST2 (0/1), WFL (0/1) on outer_residual (bfp8 352 b4).

Checks:
  1. Bit-exactness of `out` vs base (STATS_FAST=0, GRAN=4) for every non-DM arm.
  2. Float64 accuracy of forwarded `stats` (mean, rstd) across mu=0, 3, 10, 50 plus a constant-row edge case.
  3. Alternating 3-round timing on one chip, including DM=7 (zero-DRAM compute ceiling) for SF2/SF3.
  4. Optional bf16 spot check (base vs g12 vs sf1 vs sf2).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import torch
import ttnn

from tt_bio import outer_residual as OR
from tt_bio import tenstorrent as T


def emit(rec: dict, out_path: str | None) -> None:
    line = json.dumps(rec)
    print(line, flush=True)
    if out_path:
        with open(out_path, "a") as fh:
            fh.write(line + "\n")


def free_many(res) -> None:
    if isinstance(res, (tuple, list)):
        seen = set()
        for x in res:
            if x is not None and id(x) not in seen:
                seen.add(id(x))
                ttnn.deallocate(x)
    elif res is not None:
        ttnn.deallocate(res)


def timed_reps(dev, fn, reps: int) -> list[float]:
    r = fn()
    ttnn.synchronize_device(dev)
    free_many(r)
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        free_many(r)
    return ms


def stats_error_vs_fp64(out_t: torch.Tensor, st_t: torch.Tensor, eps: float = 1e-5) -> dict:
    # outer_residual stats layout: ROW_MAJOR float32 [B, n, n // 32, 64]
    # (per 32-row tile along j: 32 means, then 32 rsqrt(var + eps)).
    B, n, _, _ = out_t.shape
    x = out_t.to(torch.float64)
    ref_mean = x.mean(dim=-1)
    ref_var = ((x - ref_mean.unsqueeze(-1)) ** 2).mean(dim=-1)
    ref_rstd = (ref_var + eps).rsqrt()
    s = st_t.to(torch.float64)
    got_mean = s[..., :32].reshape(B, n, n)
    got_rstd = s[..., 32:].reshape(B, n, n)
    dm = got_mean - ref_mean
    dr = (got_rstd - ref_rstd) / ref_rstd
    return {
        "finite": bool(torch.isfinite(got_mean).all() and torch.isfinite(got_rstd).all()),
        "mean_err_rms": round(float(dm.pow(2).mean().sqrt()), 7),
        "mean_err_max": round(float(dm.abs().max()), 7),
        "rstd_rel_rms": round(float(dr.pow(2).mean().sqrt()), 7),
        "rstd_rel_max": round(float(dr.abs().max()), 7),
    }


def apply_cfg(dm: int, depth: int, gran: int, wfl: bool, sf: int, dst2: bool, acc4: bool = False,
              fast_pj: bool = False) -> None:
    OR.DM = dm
    OR.DEPTH = depth
    OR.GRAN = gran
    OR.WRITE_FLUSH = wfl
    OR.STATS_FAST = sf
    OR.DST2 = dst2
    OR.ACC4 = acc4
    OR.FAST_PJ = fast_pj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=352)
    ap.add_argument("--c", type=int, default=384)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--skip-acc", action="store_true")
    ap.add_argument("--acc-only", action="store_true")
    ap.add_argument("--out", default=None)
    A = ap.parse_args()

    dev = T.get_device()
    B, n, C = A.batch, A.n, A.c
    calls_per_design = 7 * 180 / B
    emit({
        "start": True,
        "host": os.uname().nodename,
        "arch": T.arch_name(),
        "grid": list(T.COMPUTE_GRID_MAIN),
        "n": n, "c": C, "batch": B,
        "calls_per_design": calls_per_design,
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "load1": round(os.getloadavg()[0], 2),
        "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, A.out)

    put_bf16 = lambda t: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    put_bfp8 = lambda t: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    orig = (OR.DM, OR.DEPTH, OR.GRAN, OR.WRITE_FLUSH, OR.STATS_FAST, OR.DST2, OR.ACC4, OR.FAST_PJ)

    try:
        # 1. Accuracy sweep across mu = 0, 3, 10, 50 + constant row on (B=1, n=128, C=384)
        if not A.skip_acc:
            an = 128
            for mu in (0.0, 3.0, 10.0, 50.0, "const"):
                gen = torch.Generator().manual_seed(1234 + (999 if mu == "const" else int(mu)))
                if mu == "const":
                    zh = torch.full((1, an, an, C), 7.5)
                    pih = torch.zeros((1, an, C))
                    pjh = torch.zeros((1, an, C))
                else:
                    zh = torch.randn(1, an, an, C, generator=gen) + float(mu) * torch.randn(1, an, an, 1, generator=gen)
                    pih = torch.randn(1, an, C, generator=gen) * 0.25
                    pjh = torch.randn(1, an, C, generator=gen) * 0.25
                z_d = put_bfp8(zh)
                pi_d = put_bf16(pih)
                pj_d = put_bf16(pjh)
                ref_out_t = None
                for label, gran, sf, dst2, acc4, fpj in (
                    ("sf0", 4, 0, False, False, False),
                    ("sf1", 12, 1, False, False, False),
                    ("sf1_acc4", 12, 1, False, True, False),
                    ("sf4_acc4", 12, 4, False, True, False),
                    ("sf5_acc4", 12, 5, False, True, False),
                    ("sf6_acc4", 12, 6, False, True, False),
                    ("sf7_acc4", 12, 7, False, True, False),
                    ("sf6_acc4_fpj", 12, 6, False, True, True),
                ):
                    apply_cfg(0, 2, gran, False, sf, dst2, acc4, fpj)
                    res = OR.outer_residual(z_d, pi_d, pj_d, stats_eps=1e-5)
                    ttnn.synchronize_device(dev)
                    out_dev, _, st_dev = res
                    out_t = ttnn.to_torch(out_dev)
                    st_t = ttnn.to_torch(st_dev)
                    if label == "sf0":
                        ref_out_t = out_t.clone()
                        exact_out = True
                        max_out_diff = 0.0
                    else:
                        exact_out = bool(torch.equal(out_t, ref_out_t))
                        max_out_diff = float((out_t.float() - ref_out_t.float()).abs().max())
                    err = stats_error_vs_fp64(out_t, st_t, 1e-5)
                    emit({
                        "phase": "acc_fp64",
                        "mu": mu,
                        "label": label,
                        "sf": sf,
                        "acc4": acc4,
                        "exact_out": exact_out,
                        "max_out_diff": max_out_diff,
                        "st_shape": list(st_t.shape),
                        **err,
                    }, A.out)
                    free_many(res)
                # Also check stats=False acc4 bit-exactness on bfp8 & bf16 once
                if mu == 3.0:
                    for dt_lbl, z_t in (("bfp8", z_d), ("bf16", put_bf16(zh))):
                        apply_cfg(0, 2, 4, False, 0, False, False)
                        r0 = OR.outer_residual(z_t, pi_d, pj_d, stats_eps=None)
                        ttnn.synchronize_device(dev)
                        t0 = ttnn.to_torch(r0[0]).clone()
                        free_many(r0)
                        for cfg_lbl, gran, dst2, acc4, fpj in (
                            ("dst2", 12, True, False, False),
                            ("acc4_g4", 4, False, True, False),
                            ("acc4_g12", 12, False, True, False),
                            ("acc4_g12_wfl1", 12, False, True, False),
                            ("acc4_g12_fpj", 12, False, True, True),
                        ):
                            apply_cfg(0, 2, gran, "wfl1" in cfg_lbl, 0, dst2, acc4, fpj)
                            r1 = OR.outer_residual(z_t, pi_d, pj_d, stats_eps=None)
                            ttnn.synchronize_device(dev)
                            t1 = ttnn.to_torch(r1[0])
                            emit({
                                "phase": "acc_nostats",
                                "dtype": dt_lbl,
                                "arm": cfg_lbl,
                                "exact_out": bool(torch.equal(t0, t1)),
                                "max_out_diff": float((t0.float() - t1.float()).abs().max()),
                            }, A.out)
                            free_many(r1)
                        if dt_lbl == "bf16":
                            free_many(z_t)
                free_many((z_d, pi_d, pj_d))

        if A.acc_only:
            emit({"done": True, "acc_only": True}, A.out)
            return

        # 2. Timing screen on (B, n, C) bfp8
        gen = torch.Generator().manual_seed(n * 31 + B * 7 + C)
        z_host = torch.randn(B, n, n, C, generator=gen) + 3.0 * torch.randn(B, n, n, 1, generator=gen)
        pi_host = torch.randn(B, n, C, generator=gen)
        pj_host = torch.randn(B, n, C, generator=gen)
        z = put_bfp8(z_host)
        pi = put_bf16(pi_host)
        pj = put_bf16(pj_host)

        # (name, stats, dm, depth, gran, wfl, sf, dst2, acc4, fpj, check_exact)
        ARMS = [
            ("st_base",             True,  0, 2,  4, False, 0, False, False, False, True),
            ("st_sf1_g12_acc4",     True,  0, 2, 12, False, 1, False, True,  False, True),
            ("st_sf1_g12_a4_fpj",   True,  0, 2, 12, False, 1, False, True,  True,  True),
            ("st_sf4_g12_acc4",     True,  0, 2, 12, False, 4, False, True,  False, True),
            ("st_sf4_g12_a4_w1",    True,  0, 2, 12, True,  4, False, True,  False, True),
            ("st_sf4_g12_a4_fpj",   True,  0, 2, 12, True,  4, False, True,  True,  True),
            ("st_sf5_g12_a4_w1",    True,  0, 2, 12, True,  5, False, True,  False, True),
            ("st_sf6_g12_acc4",     True,  0, 2, 12, False, 6, False, True,  False, True),
            ("st_sf6_g12_a4_w1",    True,  0, 2, 12, True,  6, False, True,  False, True),
            ("st_sf6_g12_a4_fpj",   True,  0, 2, 12, True,  6, False, True,  True,  True),
            ("st_sf7_g12_a4_w1",    True,  0, 2, 12, True,  7, False, True,  False, True),
            ("st_sf7_g12_a4_fpj",   True,  0, 2, 12, True,  7, False, True,  True,  True),
            ("st_sf4_g12_dm7",      True,  7, 2, 12, False, 4, False, True,  False, False),
            ("st_sf6_g12_dm7",      True,  7, 2, 12, False, 6, False, True,  False, False),
            ("st_sf7_g12_dm7",      True,  7, 2, 12, False, 7, False, True,  False, False),
            ("ns_base",             False, 0, 2,  4, False, 0, False, False, False, True),
            ("ns_g12_acc4_wfl1",    False, 0, 2, 12, True,  0, False, True,  False, True),
            ("ns_g12_a4_w1_fpj",    False, 0, 2, 12, True,  0, False, True,  True,  True),
            ("ns_acc4_dm7",         False, 7, 2, 12, False, 0, False, True,  False, False),
        ]

        # Correctness check vs base (st_base for stats=True, ns_base for stats=False)
        refs = {}
        for stats_flag in (True, False):
            apply_cfg(0, 2, 4, False, 0, False, False, False)
            res = OR.outer_residual(z, pi, pj, stats_eps=1e-5 if stats_flag else None)
            ttnn.synchronize_device(dev)
            refs[stats_flag] = ttnn.to_torch(res[0]).clone()
            free_many(res)

        exact_map = {}
        for name, stats_flag, dm, depth, gran, wfl, sf, dst2, acc4, fpj, chk in ARMS:
            apply_cfg(dm, depth, gran, wfl, sf, dst2, acc4, fpj)
            res = OR.outer_residual(z, pi, pj, stats_eps=1e-5 if stats_flag else None)
            ttnn.synchronize_device(dev)
            if chk:
                got = ttnn.to_torch(res[0])
                exact_map[name] = bool(torch.equal(got, refs[stats_flag]))
            else:
                exact_map[name] = None
            free_many(res)

        # Warm stock clone
        sc_ms = timed_reps(dev, lambda: ttnn.clone(z), A.reps)
        sc_med = statistics.median(sc_ms)
        emit({
            "phase": "stock_clone",
            "ms_med": round(sc_med, 4),
            "s_per_design": round(sc_med * calls_per_design / 1e3, 4),
        }, A.out)

        round_data: dict[str, list[float]] = {a[0]: [] for a in ARMS}
        for r in range(A.rounds):
            order = ARMS if r % 2 == 0 else list(reversed(ARMS))
            for name, stats_flag, dm, depth, gran, wfl, sf, dst2, acc4, fpj, _ in order:
                apply_cfg(dm, depth, gran, wfl, sf, dst2, acc4, fpj)
                ms = timed_reps(dev, lambda sf_=stats_flag: OR.outer_residual(z, pi, pj, stats_eps=1e-5 if sf_ else None), A.reps)
                med = statistics.median(ms)
                round_data[name].append(med)
                emit({"phase": "round", "r": r, "arm": name, "ms_med": round(med, 4)}, A.out)

        base_st = statistics.median(round_data["st_base"])
        base_ns = statistics.median(round_data["ns_base"])
        for name, stats_flag, dm, depth, gran, wfl, sf, dst2, acc4, fpj, _ in ARMS:
            med = statistics.median(round_data[name])
            ref_b = base_st if stats_flag else base_ns
            emit({
                "phase": "summary",
                "arm": name,
                "stats": stats_flag,
                "sf": sf, "gran": gran, "dst2": dst2, "acc4": acc4, "wfl": wfl, "fpj": fpj, "dm": dm,
                "exact": exact_map[name],
                "ms_med": round(med, 4),
                "s_per_design": round(med * calls_per_design / 1e3, 4),
                "gain_vs_group_base_s": round((ref_b - med) * calls_per_design / 1e3, 4),
                "gain_vs_st_base_s": round((base_st - med) * calls_per_design / 1e3, 4),
                "rounds": [round(x, 4) for x in round_data[name]],
            }, A.out)

        free_many((z, pi, pj))
        emit({"done": True, "load1": round(os.getloadavg()[0], 2)}, A.out)
    finally:
        apply_cfg(*orig)


if __name__ == "__main__":
    main()
