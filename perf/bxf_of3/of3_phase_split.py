#!/usr/bin/env python3
"""bxf-of3: split the 0.97 s of the page fold that is NOT trunk and NOT sampler.

`fold_timeline.py` prices `_confidence` (0.40-0.45 s) and `outside_fold` (0.50-0.75 s) as two
opaque blocks, and the route to the bar now leans on them: removing both plus ~2x on the triangle
ops meets -33.3 %. Before anyone plans against that, the blocks have to come apart -- a 0.3 s CIF
write after the card has gone idle is a very different proposition from 0.3 s of MSA resolution
that every request must pay.

`tt_baseline.build_fold(instrument=True)` already brackets the named phases of
`_predict_openfold3_one` (its PHASES table: chain read, MSA resolve, feature build, the five host
prep derivations, the on-card input atom encoder, model.fold, and the structure write), so this
runs that and reports the table. Whole-function brackets only, and `model.fold` returns host
tensors so its bracket is already synced.

**The boundary matters and is NOT changed here.** `build_fold`'s `hoist` would move the timed
region to `model.fold` only, and the bar was not measured that way: `meta["timed_region"]` for the
default is "predict_one (featurize + fold + CIF write)", which is the boundary the committed 7.77 s
/ 7.15 s numbers used. Hoisting featurisation out would not make a fold faster, it would make the
stopwatch shorter. (It also raises for every model but protenix-v2, so the temptation is moot.)
What this measures is how much of the per-request host work is per-request at all.

Usage: of3_phase_split.py --tree <tree> --reps 3 [--fast] --out out.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    for p in (tree, tree / "scripts" / "gpu_vs_tt"):
        sys.path.insert(0, str(p))
    import tt_baseline as B
    from tt_bio.main import _resolve_sampling_steps

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fx = tree / "perf" / "size512" / "fixtures"
    one_fold, meta = B.build_fold(
        "openfold3", tree / ".msa_xmodel_openfold3_512", fx / "cdk2x2_512.yaml",
        fx / "cdk2x2_512.a3m", samples=a.samples, fast=a.fast, instrument=True)[:2]

    one_fold()                      # cold: compiles, and seeds the MSA cache
    walls = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        one_fold()
        walls.append(time.perf_counter() - t0)

    pt = meta.get("phase_times")
    rec = {"fast": a.fast, "samples": a.samples, "reps": a.reps,
           "timed_region": meta.get("timed_region"),
           "wall_s": [round(w, 4) for w in walls], "wall_median_s": round(st.median(walls), 4),
           "loadavg": os.getloadavg()[0], "phase_times": pt}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=2) + "\n")

    print("timed_region: %s" % rec["timed_region"])
    print("wall median  %.3f s   load %.1f" % (rec["wall_median_s"], rec["loadavg"]))
    if not pt:
        print("NO phase_times -- instrument produced nothing; the split is not available this way")
        return
    # phase_times shape varies by harness version; print whatever it is, then a sorted table if
    # it looks like {name: seconds} or {name: [seconds, ...]}.
    try:
        flat = {}
        for k, v in (pt.items() if isinstance(pt, dict) else []):
            if isinstance(v, (int, float)):
                flat[k] = float(v)
            elif isinstance(v, (list, tuple)) and v and isinstance(v[0], (int, float)):
                flat[k] = float(st.median(v))
        if flat:
            w = rec["wall_median_s"]
            for k, v in sorted(flat.items(), key=lambda kv: -kv[1]):
                print("   %-52s %7.4f s  %5.1f%%" % (k, v, 100 * v / w))
            print("   %-52s %7.4f s  %5.1f%%" % ("SUM OF NAMED PHASES", sum(flat.values()),
                                                 100 * sum(flat.values()) / w))
        else:
            print(json.dumps(pt, indent=2)[:3000])
    except Exception as e:                                    # noqa: BLE001
        print("could not tabulate phase_times (%s); raw:" % e)
        print(json.dumps(pt, indent=2)[:3000])


if __name__ == "__main__":
    main()
