#!/usr/bin/env python3
"""What changing only the seed moves an arm by, at the size the grade actually runs at.

A KS bar is only as good as the floor it is read against, and the campaign's calibrated binder
floor was measured at 256 tokens on 2x40 designs. At 128 tokens the radius-of-gyration
distribution is narrower, so the same numeric bar is a different bar. This takes the four seed
legs of ONE arm (same build, same chip, 16 designs each) and reports, for every 2-vs-2 split of
those seeds, the same KS statistic and median shift the grade reports. That envelope is the
seed noise the arm already carries, measured at this size, against which a lever's move is read.

    python3 seedsplit_floor.py --leg <dir> --leg <dir> --leg <dir> --leg <dir> --json out.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import quality  # noqa: E402  (perf/rfd4/quality.py)
import stats  # noqa: E402

COLUMNS = ["geom.radius_of_gyration", "geom.frac_ca_bond_outlier", "geom.ca_clash_frac"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", action="append", required=True,
                    help="one seed leg: a directory of *.cif, all from the same seed")
    ap.add_argument("--label", default="")
    ap.add_argument("--chain", default=None)
    ap.add_argument("--permutations", type=int, default=stats.DEFAULT_PERMUTATIONS)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    legs = {}
    for leg in args.leg:
        arm = quality.load_arm(leg, chain=args.chain)
        legs[leg] = {col: quality._column(arm, col) for col in COLUMNS}
        legs[leg]["_n"] = arm["n_designs_parsed"]
    names = list(legs)
    if len(names) < 4 or len(names) % 2:
        ap.error(f"need an even number >= 4 of seed legs, got {len(names)}")

    out = {"label": args.label, "legs": {n: legs[n]["_n"] for n in names}, "splits": []}
    half = len(names) // 2
    seen = set()
    for combo in itertools.combinations(names, half):
        rest = tuple(n for n in names if n not in combo)
        key = frozenset([combo, rest])
        if key in seen:
            continue
        seen.add(key)
        entry = {"a": [pathlib.Path(n).parts[-3] for n in combo],
                 "b": [pathlib.Path(n).parts[-3] for n in rest], "metrics": {}}
        for col in COLUMNS:
            a = np.concatenate([legs[n][col] for n in combo])
            b = np.concatenate([legs[n][col] for n in rest])
            ks = stats.ks_2samp(a, b, permutations=args.permutations)
            entry["n_a"], entry["n_b"] = int(a.size), int(b.size)
            entry["metrics"][col] = {"d": round(ks.d, 6), "p": round(ks.p, 6),
                                     "delta_median_abs": round(abs(ks.delta_median), 6),
                                     "median_a": round(ks.median_tt, 6),
                                     "median_b": round(ks.median_ref, 6)}
        out["splits"].append(entry)

    out["envelope"] = {}
    for col in COLUMNS:
        ds = [s["metrics"][col]["d"] for s in out["splits"]]
        dm = [s["metrics"][col]["delta_median_abs"] for s in out["splits"]]
        ps = [s["metrics"][col]["p"] for s in out["splits"]]
        out["envelope"][col] = {"d_min": min(ds), "d_max": max(ds), "p_min": min(ps),
                                "delta_median_abs_min": min(dm), "delta_median_abs_max": max(dm),
                                "n_splits": len(ds)}
    text = json.dumps(out, indent=1)
    if args.json:
        pathlib.Path(args.json).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
