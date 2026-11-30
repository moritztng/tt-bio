"""The lane width of a batch of RFD4 designs, A/B in whole designs: one process, one chip, widths alternated.

    TT_VISIBLE_DEVICES=<chip> python perf/rfd4/bhlane/lanes.py --spec <yaml> --weights <bundle> --out <json> \
        --designs 8 --widths 8,4 --reps 20

Every timed call designs the same `--designs` designs (seed + rep, `rng="per_design"`, so design i draws the same noise
at every width) as lanes of one width. A rep runs every width once, in the listed order on even reps and reversed on
odd ones, so drift in clock or host load lands on both arms. The last width listed is the base of the ratios. Each call
records the AICLK sampled during it, load1, the trunk passes the card counted and one digest a design: a design must
not depend on the lane it rode in, and where its digest does move the coordinate difference is reported in Angstrom.
One warm-up call a width (seed + 1000) pays the compile and is not timed. The JSON is rewritten after every rep.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--designs", type=int, required=True)
    ap.add_argument("--widths", required=True, help="lane widths, comma separated; the last is the base")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    widths = [int(w) for w in a.widths.split(",")]

    from tt_bio import rfd4
    from tt_bio.rfd4 import engine as E

    out = Path(a.out)
    engine = E.DesignEngine(a.weights, recipe="thinking_medium")
    ex = rfd4.prepare_examples(a.spec, out.parent / (out.stem + "-inputs"))[0]
    features, _ = rfd4.featurize(ex.cif, seed=a.seed)
    nsteps = engine.spec.nsteps

    def call(width, seed):
        engine.max_parallel_samples = width
        before = engine.trunk.counted["passes"]
        with clocksample.during(period=1.0) as clk:
            t0 = time.perf_counter()
            o = engine.design(features, num_designs=a.designs, nsteps=nsteps, seed=seed, rng="per_design")
            wall = time.perf_counter() - t0
        cs = clk.summary().get(0) or {}
        return o, {"width": width, "width_achieved": engine.chunk_width, "design_s": round(wall, 3),
                   "s_per_design": round(wall / a.designs, 4), "aiclk_mhz": cs.get("median"),
                   "aiclk_min_mhz": cs.get("min"), "aiclk_samples": cs.get("n", 0),
                   "load1": round(os.getloadavg()[0], 2),
                   "trunk_passes_per_design": (engine.trunk.counted["passes"] - before) / a.designs,
                   "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    rows, warm = [], []
    for w in widths:
        _, r = call(w, a.seed + 1000)
        warm.append(r)
        print(json.dumps({"kind": "warmup", **r}), flush=True)
    base = widths[-1]
    for rep in range(a.reps):
        outs = {}
        for w in (widths if rep % 2 == 0 else widths[::-1]):
            outs[w], r = call(w, a.seed + rep)
            rows.append({"rep": rep, **r})
        ref = outs[base]
        for r in rows[-len(widths):]:
            o = outs[r["width"]]
            dx = (o.coords_nm.float() - ref.coords_nm.float()) * 10.0
            r["digests"] = o.digests()
            r["digests_equal_base"] = sum(x == y for x, y in zip(o.digests(), ref.digests()))
            r["max_abs_A_vs_base"] = round(float(dx.abs().max()), 5)
            r["rms_A_vs_base"] = round(float(dx.pow(2).mean().sqrt()), 5)
            print(json.dumps({"kind": "timed", **r}), flush=True)
        per = {w: [r for r in rows if r["width"] == w] for w in widths}
        summary = {}
        for w in widths:
            s = [r["s_per_design"] for r in per[w]]
            ratio = [b["s_per_design"] / r["s_per_design"] for r, b in zip(per[w], per[base])]
            summary[w] = {"s_per_design_median": statistics.median(s), "s_per_design_min": min(s),
                          "paired_speedup_vs_base_median": round(statistics.median(ratio), 4),
                          "paired_speedup_vs_base_min_max": [round(min(ratio), 4), round(max(ratio), 4)],
                          "aiclk_median_of_calls": statistics.median([r["aiclk_mhz"] or 0 for r in per[w]]),
                          "aiclk_min": min(r["aiclk_min_mhz"] or 0 for r in per[w]),
                          "load1_max": max(r["load1"] for r in per[w]),
                          "width_achieved": sorted({r["width_achieved"] for r in per[w]}),
                          "designs_same_digest_as_base": sum(r["digests_equal_base"] for r in per[w]),
                          "designs_compared": a.designs * len(per[w]),
                          "max_abs_A_vs_base": max(r["max_abs_A_vs_base"] for r in per[w]),
                          "rms_A_vs_base_max": max(r["rms_A_vs_base"] for r in per[w])}
        out.write_text(json.dumps({"spec": a.spec, "designs": a.designs, "widths": widths, "base": base,
                                   "reps_done": rep + 1, "levers": os.environ.get("TT_BIO_LEVERS"),
                                   "summary": summary, "warmup": warm, "rows": rows}, indent=1))
    print(json.dumps({"kind": "summary", **{str(k): v for k, v in summary.items()}}), flush=True)


if __name__ == "__main__":
    main()
