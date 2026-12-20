"""Focused Blackhole `bmm_res` `b_split` v2 sweep (`[4, 256, 512, 512]` bfloat8_b, DRAM, HiFi2).

Checks bit-equality (`torch.equal`) against default `origin/main` for every arm, then times interleaved
forward/reverse rounds with in-fold `AICLK` sampling. Reports exact `no_mm` (`abl=1`) gap separately.

usage: TT_VISIBLE_DEVICES=2 timeout 480 /home/ttuser/tt-bio-dev/env/bin/python \\
    perf/rfd4/bh_bmm_res/sweep_bs_v2.py --out out_v2.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--dir", choices=["both", "tri_out", "tri_in"], default="both")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
from tt_bio import bmm_res as BR, tenstorrent as T  # noqa: E402
from tt_bio.rfd4.trunk import compute_kernel_config  # noqa: E402
import clocksample  # noqa: E402


def emit(rec: dict) -> None:
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def up(t: torch.Tensor, dev, dtype=ttnn.bfloat8_b):
    return ttnn.from_torch(
        t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def timed(dev, f) -> float:
    out = f()
    ttnn.synchronize_device(dev)
    if out is not None:
        ttnn.deallocate(out)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        out = f()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        if out is not None:
            ttnn.deallocate(out)
    return round(statistics.median(ms), 4)


ARMS_OUT: list[tuple[str, dict]] = [
    ("base", {"tail_split": 1, "a_depth": 2, "read_rot": True}),
    ("v1", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 96}),
    ("v1_ovlp", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 96, "b_ovlp": True}),
    ("v1_ovlp_bp0", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True}),
    ("v1_m2n2", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 96, "m2n2": True}),
    ("v1_ovlp_m2n2", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 96, "b_ovlp": True, "m2n2": True}),
    ("v1_ovlp_m2n2_bp0", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("v1_ovlp_m2n2_bp32", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 32, "b_ovlp": True, "m2n2": True}),
    ("v1_ovlp_m2n2_bp64", {"b_split_cols": 4, "tail_split": 2, "a_depth": 2, "b_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("bs8_ovlp_bp0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True}),
    ("bs8_ovlp_m2n2_bp0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs4_ovlp_ac4_ad8", {"b_split_cols": 4, "tail_split": 2, "a_depth": 8, "bs_a_chunk": 4, "b_pace": 0, "b_ovlp": True}),
    ("bs4_ovlp_ac4_ad8_m2n2", {"b_split_cols": 4, "tail_split": 2, "a_depth": 8, "bs_a_chunk": 4, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs4_ovlp_bulk_ac4_ad32", {"b_split_cols": 4, "tail_split": 2, "a_depth": 32, "a_bulk": True, "bs_a_chunk": 4, "b_pace": 0, "b_ovlp": True}),
    ("bs4_ovlp_bulk_ac4_ad32_m2n2", {"b_split_cols": 4, "tail_split": 2, "a_depth": 32, "a_bulk": True, "bs_a_chunk": 4, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs8_ovlp_bulk_ac4_ad32_m2n2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "bs_a_chunk": 4, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs6_ovlp_m2n2_bp0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs2_ovlp_m2n2_bp0", {"b_split_cols": 2, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
]

ARMS_IN: list[tuple[str, dict]] = [
    ("base", {"tail_split": 1, "a_depth": 2, "read_rot": True}),
    ("v1", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "b_pace": 32, "a_pace": 64}),
    ("v1_ovlp", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True}),
    ("v1_ovlp_bp0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "b_pace": 0, "a_pace": 64, "b_ovlp": True}),
    ("v1_ovlp_af", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("tr2_ad32_ovlp_m2n2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "ta_rows": 2, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("tr2_ad32_ovlp_m2n2_bp0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "ta_rows": 2, "b_pace": 0, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("tr2_ad32_ovlp_m2n2_af", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "ta_rows": 2, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
    ("tr2_ad32_m2n2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 32, "a_bulk": True, "ta_rows": 2, "b_pace": 32, "a_pace": 64, "m2n2": True}),
    ("tr1_ad16_ovlp", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True}),
    ("tr4_ad16_ovlp", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 4, "b_pace": 32, "a_pace": 64, "b_ovlp": True}),
    ("tr8_ad16_ovlp", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 32, "a_pace": 64, "b_ovlp": True}),
    ("tr4_ad16_ovlp_m2n2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 4, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("tr8_ad16_ovlp_m2n2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("tr4_ad16_ovlp_m2n2_bp0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 4, "b_pace": 0, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("tr8_ad16_ovlp_m2n2_bp0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 0, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("tr8_ad16_ovlp_m2n2_af", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
    ("tr8_ad16_ovlp_m2n2_ap0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 0, "a_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs4_tr8_ad16_ovlp_m2n2", {"b_split_cols": 4, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
    ("bs12_tr8_ad16_ovlp_m2n2", {"b_split_cols": 12, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True}),
]

dev = T.get_device()
ckc_base = T.trunk_compute_kernel_config(compute_kernel_config())
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi2,
    fp32_dest_acc_en=True,
    math_approx_mode=ckc_base.math_approx_mode,
    packer_l1_acc=ckc_base.packer_l1_acc,
)
B, C, n = 4, 256, 512
calls_per_dir = 21 * 60 / B  # 315/dir at b4
total_gb = 3.0 * B * C * n * n * (1088.0 / 1024.0) / 1e9
gen = torch.Generator().manual_seed(n * 19 + B)
a = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev, ttnn.bfloat8_b)
b = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev, ttnn.bfloat8_b)

dirs = []
if A.dir in ("both", "tri_out"):
    dirs.append(("tri_out", False, True, ARMS_OUT))
if A.dir in ("both", "tri_in"):
    dirs.append(("tri_in", True, False, ARMS_IN))

for label, ta, tb, arms in dirs:
    rec = {"op": "bmm_res_v2", "dir": label, "ta": ta, "tb": tb, "bit_equal": {}, "skipped": {}}

    def make_call(cfg):
        def run():
            return BR.matmul(
                a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                rot=True, out_dtype=ttnn.bfloat8_b, **cfg,
            )
        return run

    valid = []
    ref = None
    for name, cfg in arms:
        try:
            out = make_call(cfg)()
            if out is None:
                rec["skipped"][name] = "declined"
                continue
            ttnn.synchronize_device(dev)
            ht = ttnn.to_torch(out).float()
            ttnn.deallocate(out)
        except Exception as exc:
            rec["skipped"][name] = f"{type(exc).__name__}: {exc}"
            continue
        if ref is None:
            ref = ht
            rec["bit_equal"][name] = True
        else:
            eq = bool(torch.equal(ref, ht))
            rec["bit_equal"][name] = eq
            if not eq:
                rec[f"max_abs_{name}"] = float((ref - ht).abs().max())
        if rec["bit_equal"][name]:
            valid.append((name, cfg))

    ms = {name: [] for name, _ in valid}
    with clocksample.during(period=0.5) as clk:
        for r in range(A.rounds):
            order = valid if r % 2 == 0 else list(reversed(valid))
            for name, cfg in order:
                ms[name].append(timed(dev, make_call(cfg)))

    med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
    rec["ms"] = med
    rec["ms_rounds"] = ms
    rec["aiclk"] = clk.summary()
    rec["gb_per_s"] = {k: round(total_gb / (v / 1e3), 2) for k, v in med.items()}
    if "base" in med:
        rec["saved_s_per_design"] = {k: round((med["base"] - med[k]) * calls_per_dir / 1e3, 4) for k in med}
    if "v1" in med:
        rec["delta_vs_v1_ms"] = {k: round(med[k] - med["v1"], 4) for k in med}
    emit(rec)

for t in (a, b):
    ttnn.deallocate(t)
emit({"done": True})
