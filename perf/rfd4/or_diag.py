#!/usr/bin/env python3
"""Diagnose RFD4 outer_residual on bfloat8_b (and optional bfloat16), plus pair_recycle & rms_pair_bias baselines.

Measures DRAM/walk/OR_STATS/WFL/GRAN decomposition on the exact shape the trunk runs:
  - WH normal (since d105ca2e1c): 352 b4 bfloat8_b, OR_STATS=1 (tri_out) and OR_STATS=0 (tri_in)
  - BH 512 b16 / 256 b32: bfloat8_b, OR_STATS=0

Usage:
    TT_VISIBLE_DEVICES=<chip> timeout 600 python perf/rfd4/or_diag.py --n 352 --batch 4 --out diag.jsonl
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

import clocksample
from tt_bio import dit_pair_bias as DPB
from tt_bio import outer_residual as OR
from tt_bio import pair_recycle as PR
from tt_bio import tenstorrent as T
from tt_bio.rfd4 import trunk as TR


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=352)
    ap.add_argument("--c", type=int, default=384)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dtypes", default="bfp8", help="comma-separated: bfp8,bf16")
    ap.add_argument("--stats", default="1,0", help="comma-separated: 1,0")
    ap.add_argument("--mu", type=float, default=3.0)
    ap.add_argument("--skip-aux", action="store_true", help="skip pair_recycle and rms_pair_bias baselines")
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
        "n": n,
        "c": C,
        "batch": B,
        "calls_per_design": calls_per_design,
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "load1": round(os.getloadavg()[0], 2),
        "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, A.out)

    gen = torch.Generator().manual_seed(n * 31 + B * 7 + C)
    z_host = torch.randn(B, n, n, C, generator=gen) + A.mu * torch.randn(B, n, n, 1, generator=gen)
    pi_host = torch.randn(B, n, C, generator=gen)
    pj_host = torch.randn(B, n, C, generator=gen)

    put_bf16 = lambda t: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pi = put_bf16(pi_host)
    pj = put_bf16(pj_host)

    orig = (OR.DM, OR.DEPTH, OR.GRAN, OR.WRITE_FLUSH)

    # (name, dm, depth, gran, wfl, check_exact)
    ARMS = [
        ("base", 0, 2, 4, False, True),
        ("wfl1", 0, 2, 4, True, True),
        ("gran6", 0, 2, 6, False, True),
        ("gran12", 0, 2, 12, False, True),
        ("gran12_wfl1", 0, 2, 12, True, True),
        ("depth4_g4", 0, 4, 4, False, True),
        ("depth4_g4_wfl1", 0, 4, 4, True, True),
        ("dm1_nozrd", 1, 2, 4, False, False),
        ("dm2_nopj", 2, 2, 4, False, False),
        ("dm4_nowr", 4, 2, 4, False, False),
        ("dm7_comp", 7, 2, 4, False, False),
        ("dm8_nocp", 8, 2, 4, False, False),
        ("dm16_nostpg", 16, 2, 4, False, False),
        ("dm32_copy", 32, 2, 4, False, False),
        ("dm64_seq", 64, 2, 4, False, False),
        ("dm96_seqcp", 96, 2, 4, False, False),
        ("dm64_g12_wfl1", 64, 2, 12, True, False),
    ]

    try:
        for dt_name in (s.strip() for s in A.dtypes.split(",") if s.strip()):
            zdt = ttnn.bfloat8_b if dt_name == "bfp8" else ttnn.bfloat16
            tile_bytes = 1088 if dt_name == "bfp8" else 2048
            nt, kt = n // 32, C // 32
            bytes_rw_mb = 2 * B * n * nt * kt * tile_bytes / 1e6
            z = ttnn.from_torch(
                z_host.contiguous(), dtype=zdt, layout=ttnn.TILE_LAYOUT,
                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            # Stock clone reference for this dtype
            clone_ms = []
            with clocksample.during(period=0.5) as clk:
                clone_ms = timed_reps(dev, lambda: ttnn.clone(z), A.reps)
            clone_med = round(statistics.median(clone_ms), 4)
            emit({
                "op": "stock_clone",
                "dtype": dt_name,
                "n": n,
                "batch": B,
                "bytes_rw_mb": round(bytes_rw_mb, 1),
                "ms": clone_med,
                "gbps": round(bytes_rw_mb / clone_med, 1),
                "s_per_design": round(clone_med * calls_per_design / 1e3, 3),
                "aiclk": clk.summary(),
            }, A.out)

            for st_flag in (int(s.strip()) for s in A.stats.split(",") if s.strip()):
                eps = 1e-5 if st_flag else None
                arms = [a for a in ARMS if st_flag or a[0] != "dm16_nostpg"]

                def make_fn(dm, depth, gran, wfl):
                    def run():
                        OR.DM, OR.DEPTH, OR.GRAN, OR.WRITE_FLUSH = dm, depth, gran, wfl
                        try:
                            res = OR.outer_residual(z, pi, pj, stats_eps=eps)
                            assert res is not None, f"outer_residual declined: {(dt_name, st_flag, dm, depth, gran, wfl)}"
                            return res
                        finally:
                            OR.DM, OR.DEPTH, OR.GRAN, OR.WRITE_FLUSH = orig
                    return run

                # Correctness / bit-exactness check
                ref_o = ref_s = None
                exact = {}
                for name, dm, depth, gran, wfl, chk in arms:
                    if not chk:
                        continue
                    res = make_fn(dm, depth, gran, wfl)()
                    ttnn.synchronize_device(dev)
                    ho = ttnn.to_torch(res[0]).float()
                    hs = ttnn.to_torch(res[2]).float() if st_flag else None
                    free_many(res)
                    if ref_o is None:
                        ref_o, ref_s = ho, hs
                        exact[name] = True
                    else:
                        eq = bool(torch.equal(ref_o, ho)) and (hs is None or bool(torch.equal(ref_s, hs)))
                        exact[name] = eq
                        if not eq:
                            exact[f"{name}_max_abs"] = [
                                float((ref_o - ho).abs().max()),
                                float((ref_s - hs).abs().max()) if hs is not None else 0.0,
                            ]
                del ref_o, ref_s

                # Interleaved timing across rounds
                samples: dict[str, list[float]] = {a[0]: [] for a in arms}
                with clocksample.during(period=0.5) as clk:
                    for r in range(A.rounds):
                        order = arms if r % 2 == 0 else list(reversed(arms))
                        for name, dm, depth, gran, wfl, _ in order:
                            v = timed_reps(dev, make_fn(dm, depth, gran, wfl), A.reps)
                            samples[name].append(round(statistics.median(v), 4))

                med = {k: round(statistics.median(v), 4) for k, v in samples.items()}
                base = med["base"]
                rec = {
                    "op": "outer_residual",
                    "dtype": dt_name,
                    "stats": bool(st_flag),
                    "n": n,
                    "c": C,
                    "batch": B,
                    "bytes_rw_mb": round(bytes_rw_mb, 1),
                    "exact": exact,
                    "ms": med,
                    "ms_rounds": samples,
                    "gbps_base": round(bytes_rw_mb / base, 1),
                    "base_s_per_design": round(base * calls_per_design / 1e3, 3),
                    "saved_s_per_design": {k: round((base - v) * calls_per_design / 1e3, 3) for k, v in med.items()},
                    "aiclk": clk.summary(),
                    "load1": round(os.getloadavg()[0], 2),
                    "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                emit(rec, A.out)

            # Aux baselines: pair_recycle (120/design) and rms_pair_bias (180/design)
            if not A.skip_aux:
                init_t = ttnn.from_torch(
                    torch.randn(B, n, n, C, generator=gen).contiguous(),
                    dtype=zdt, layout=ttnn.TILE_LAYOUT,
                    device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                g_h = 1.0 + 0.2 * torch.randn(C, generator=gen)
                w_h = torch.randn(C, C, generator=gen) / (C ** 0.5)
                wf = PR.weight(g_h, w_h, dev)
                assert PR.eligible(z, init_t, wf), f"pair_recycle declined for {dt_name}"
                ckc = TR.compute_kernel_config()
                pb_w = DPB.rms_weight([torch.randn(C, 12, generator=gen) / (C ** 0.5)], dev)
                assert DPB.rms_eligible(z, pb_w), f"rms_pair_bias declined for {dt_name}"

                pr_rounds, pb_rounds = [], []
                with clocksample.during(period=0.5) as clk:
                    for _ in range(A.rounds):
                        pr_rounds.append(round(statistics.median(
                            timed_reps(dev, lambda: PR.pair_recycle(z, init_t, wf, TR.EPS, ckc.math_fidelity), A.reps)
                        ), 4))
                        pb_rounds.append(round(statistics.median(
                            timed_reps(dev, lambda: DPB.rms_pair_bias(z, pb_w, TR.EPS, 12, n_out=1, fidelity=ckc.math_fidelity), A.reps)
                        ), 4))
                pr_med = round(statistics.median(pr_rounds), 4)
                pb_med = round(statistics.median(pb_rounds), 4)
                emit({
                    "op": "aux_baselines",
                    "dtype": dt_name,
                    "n": n,
                    "c": C,
                    "batch": B,
                    "pair_recycle_ms": pr_med,
                    "pair_recycle_rounds": pr_rounds,
                    "pair_recycle_s_per_design": round(pr_med * (120 / B) / 1e3, 3),
                    "rms_pair_bias_1g_ms": pb_med,
                    "rms_pair_bias_1g_rounds": pb_rounds,
                    "rms_pair_bias_1g_s_per_design": round(pb_med * (180 / B) / 1e3, 3),
                    "aiclk": clk.summary(),
                    "load1": round(os.getloadavg()[0], 2),
                }, A.out)
                ttnn.deallocate(init_t)
                ttnn.deallocate(wf)
                ttnn.deallocate(pb_w)

            ttnn.deallocate(z)
    finally:
        OR.DM, OR.DEPTH, OR.GRAN, OR.WRITE_FLUSH = orig
        ttnn.deallocate(pi)
        ttnn.deallocate(pj)


if __name__ == "__main__":
    main()
