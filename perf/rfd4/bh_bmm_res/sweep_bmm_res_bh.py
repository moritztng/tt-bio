"""Standalone Blackhole `bmm_res` 512 b4 parity + interleaved sweep (`[4, 256, 512, 512]` bfloat8_b, DRAM, HiFi2).

Checks bit-equality (`torch.equal`) against `origin/main` default (`tail_split=1, a_depth=2, read_rot=True`) for every
candidate arm across both `tri_out (ta=0, tb=1)` and `tri_in (ta=1, tb=0)` with `rot=True` (RFD4 `cm_rot`), then times
all arms interleaved in alternating forward/reverse rounds while sampling `AICLK` during execution.

Also supports `--check-shapes` to check `256 b32` and `128 b128` for regression when evaluating shared-path changes.

usage: TT_VISIBLE_DEVICES=2 timeout 900 /home/ttuser/tt-bio-dev/env/bin/python \\
    perf/rfd4/bh_bmm_res/sweep_bmm_res_bh.py --out out.jsonl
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
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--channels", type=int, default=256)
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--no-rot", action="store_true")
ap.add_argument("--only", default="", help="comma-separated subset of arm names")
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


ARMS: list[tuple[str, dict]] = [
    ("base", {"tail_split": 1, "a_depth": 2, "read_rot": True, "row_rot": False, "a_bulk": False}),
    ("rr0", {"tail_split": 1, "a_depth": 2, "read_rot": False, "row_rot": False, "a_bulk": False}),
    ("ts2", {"tail_split": 2, "a_depth": 2, "read_rot": True, "row_rot": False, "a_bulk": False}),
    ("ts2_rrot", {"tail_split": 2, "a_depth": 2, "read_rot": True, "row_rot": True, "a_bulk": False}),
    ("ad4_ts2", {"tail_split": 2, "a_depth": 4, "read_rot": True, "row_rot": False, "a_bulk": False}),
    ("ad8_ts2", {"tail_split": 2, "a_depth": 8, "read_rot": True, "row_rot": False, "a_bulk": False}),
    ("ad16", {"tail_split": 1, "a_depth": 16, "read_rot": True, "row_rot": False, "a_bulk": False}),
    ("ad16_ts2", {"tail_split": 2, "a_depth": 16, "read_rot": True, "row_rot": False, "a_bulk": False}),
    ("ad16_bulk", {"tail_split": 1, "a_depth": 16, "read_rot": True, "row_rot": False, "a_bulk": True}),
    ("ad16_bulk_ts2", {"tail_split": 2, "a_depth": 16, "read_rot": True, "row_rot": False, "a_bulk": True}),
    ("ad16_bulk_rrot_ts2", {"tail_split": 2, "a_depth": 16, "read_rot": True, "row_rot": True, "a_bulk": True}),
    ("ts2_bp32", {"tail_split": 2, "a_depth": 2, "read_rot": True, "row_rot": False, "a_bulk": False, "b_pace": 32}),
    ("ts2_bp64", {"tail_split": 2, "a_depth": 2, "read_rot": True, "row_rot": False, "a_bulk": False, "b_pace": 64}),
    ("ad16_bulk_ts2_bp64", {"tail_split": 2, "a_depth": 16, "read_rot": True, "row_rot": True, "a_bulk": True, "b_pace": 64}),
    ("ra_d2_ts2", {"res_a": True, "depth": 2, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 4, "a_pace": 0, "b_pace": 0}),
    ("ra_d4_ts2", {"res_a": True, "depth": 4, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 4, "a_pace": 0, "b_pace": 0}),
    ("ra_d4_ac16_od4_ts2", {"res_a": True, "depth": 4, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 16, "out_depth": 4, "a_pace": 0, "b_pace": 0}),
    ("ra_d8_ts2", {"res_a": True, "depth": 8, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 4, "a_pace": 0, "b_pace": 0}),
    ("ra_d16_ts2", {"res_a": True, "depth": 16, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 4, "a_pace": 0, "b_pace": 0}),
    ("ra_d8_ap4_bp8_ts2", {"res_a": True, "depth": 8, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 4, "a_pace": 4, "b_pace": 8}),
    ("ra_d4_ts1_tn2", {"res_a": True, "depth": 4, "tail_split": 1, "tail_n_split": 2, "a_chunk_rows": 4, "a_pace": 0, "b_pace": 0}),
    ("ra_d4_ts2_ag4", {"res_a": True, "depth": 4, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 4, "ag_raw": 4, "a_raw_tiles": 8, "a_pace": 0, "b_pace": 0}),
    ("ra_d16_ac16_od4_ts2", {"res_a": True, "depth": 16, "tail_split": 2, "tail_n_split": 1, "a_chunk_rows": 16, "out_depth": 4, "a_pace": 0, "b_pace": 0}),
]

if A.only:
    want = {x.strip() for x in A.only.split(",") if x.strip()}
    ARMS = [(name, cfg) for name, cfg in ARMS if name in want or name == "base"]

dev = T.get_device()
ckc_base = T.trunk_compute_kernel_config(compute_kernel_config())
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi2,
    fp32_dest_acc_en=True,
    math_approx_mode=ckc_base.math_approx_mode,
    packer_l1_acc=ckc_base.packer_l1_acc,
)
grid = dev.compute_with_storage_grid_size()
B, C, n = A.batch, A.channels, A.n
rot = not A.no_rot
calls_per_dir = 21 * 60 / B  # depth-3 = 21 tri_out + 21 tri_in; 60/B depth-3 calls per design -> 315/dir at b4
total_gb = 3.0 * B * C * n * n * (1088.0 / 1024.0) / 1e9

emit({
    "start": True, "n": n, "batch": B, "channels": C, "rot": rot,
    "grid": [grid.x, grid.y], "cores": grid.x * grid.y, "arch": T.arch_name(),
    "fidelity": str(ckc.math_fidelity), "total_gb_per_call": round(total_gb, 4),
    "arms": [name for name, _ in ARMS],
    "dram_banks": int(ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).num_banks),
})

gen = torch.Generator().manual_seed(n * 19 + B)
a = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev, ttnn.bfloat8_b)
b = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev, ttnn.bfloat8_b)

for label, ta, tb in (("tri_out", False, True), ("tri_in", True, False)):
    rec = {"op": "bmm_res", "dir": label, "ta": ta, "tb": tb, "n": n, "batch": B, "rot": rot,
           "bit_equal": {}, "ms": {}, "gb_per_s": {}, "skipped": {}}

    def make_call(cfg):
        def run():
            out = BR.matmul(
                a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                rot=rot, out_dtype=ttnn.bfloat8_b, **cfg,
            )
            return out
        return run

    valid_arms = []
    ref = None
    for name, cfg in ARMS:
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
        valid_arms.append((name, cfg))

    ms = {name: [] for name, _ in valid_arms}
    with clocksample.during(period=0.5) as clk:
        for r in range(A.rounds):
            order = valid_arms if r % 2 == 0 else list(reversed(valid_arms))
            for name, cfg in order:
                ms[name].append(timed(dev, make_call(cfg)))

    med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
    rec["ms"] = med
    rec["ms_rounds"] = ms
    rec["aiclk"] = clk.summary()
    rec["gb_per_s"] = {k: round(total_gb / (v / 1e3), 2) for k, v in med.items()}
    if "base" in med:
        rec["saved_s_per_design"] = {k: round((med["base"] - med[k]) * calls_per_dir / 1e3, 4) for k in med}
    emit(rec)

for t in (a, b):
    ttnn.deallocate(t)
emit({"done": True})
