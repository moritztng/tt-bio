#!/usr/bin/env python3
"""Summarise a set of bzg_cell1 runs: one row per chip plus the median cell.

Usage: sum_cell.py out/cell77_c*.json
"""
from __future__ import annotations

import json
import statistics as st
import sys


def main() -> int:
    files = sys.argv[1:]
    if not files:
        print(__doc__)
        return 2
    rows = []
    for f in sorted(files):
        d = json.load(open(f))
        s = d.get("summary")
        if not s:
            print(f, "NO SUMMARY")
            continue
        digests = sorted({x for b in d["blocks"] + d["warmup"] for x in b["digests"]})
        rows.append((d["chip"], s, digests))
    print("| chip | blocks | folds | steady wall s | s/fold | block med s | CV % | AICLK med (min-max block med) | clock artifacts | load | main_cpu | proc_cpu |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for chip, s, _ in sorted(rows):
        print(f"| {chip} | {s['n_blocks']} | {s['n_folds']} | {s['steady_wall_s']:.1f} | **{s['mean_s_per_fold']:.4f}** | "
              f"{s['block_median_s_per_fold']:.4f} | {s['cv_pct']:.2f} | {s['aiclk_median_of_blocks']:.0f} "
              f"({s['aiclk_min_block_median']:.0f}-{s['aiclk_max_block_median']:.0f}) | {s['n_clock_artifacts']} | "
              f"{s['loadavg_min']:.1f}-{s['loadavg_max']:.1f} | {s['main_cpu_s_per_fold']:.3f} | {s['proc_cpu_s_per_fold']:.3f} |")
    vals = [r[1]["mean_s_per_fold"] for r in rows]
    clks = [r[1]["aiclk_median_of_blocks"] for r in rows]
    sets = {tuple(r[2]) for r in rows}
    print()
    print(f"n={len(vals)} median {st.median(vals):.4f} s/fold  mean {st.mean(vals):.4f}  min {min(vals):.4f}  max {max(vals):.4f}")
    print(f"AICLK median of block medians: {st.median(clks):.0f} MHz (range {min(clks):.0f}-{max(clks):.0f})")
    print(f"distinct digest sets across chips: {len(sets)}  (first chip set size {len(rows[0][2])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
