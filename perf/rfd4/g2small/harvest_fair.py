# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Harvest a directory of `perf/rfd4/fair/run.py` output dirs into one comparable table.

    python3 harvest_fair.py <out_dir> [--json OUT.json] [--base ARM] [--target-dps X]

Each `fair_<arm>/runs.jsonl` contributes its warm `measure` rows: median/max designs per second, the
design and write seconds, and the AICLK median and minimum sampled during those batches (a number
without its clock is not a measurement). Arms that ran the same `(size, batch, lane_width)` are
grouped, so a bit-exact lever is checked against its reference by digest: identical warm digests at
the same seed mean the lever did not move a single output bit.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _warm(d: Path):
    """Warm measure rows of one fair output dir, oldest first."""
    f = d / "runs.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            out.append(r)
    return out


def arm(d: Path):
    """One arm's summary, or None when it produced no warm batch."""
    rows = _warm(d)
    if not rows:
        return None
    dps = [r["designs_per_s"] for r in rows]
    clk = [r["aiclk_mhz"] for r in rows if r.get("aiclk_mhz")]
    clk_min = [r["aiclk_min_mhz"] for r in rows if r.get("aiclk_min_mhz")]
    return {
        "name": d.name[5:] if d.name.startswith("fair_") else d.name,
        "n_warm": len(rows),
        "size": rows[0].get("size"),
        "batch": rows[0].get("batch"),
        "lane_width": rows[0].get("lane_width"),
        "dps_med": round(statistics.median(dps), 5),
        "dps_max": round(max(dps), 5),
        "dps_all": [round(x, 5) for x in dps],
        "wall_s": round(statistics.median(r["wall_s"] for r in rows), 2),
        "design_s": round(statistics.median(r["design_s"] for r in rows), 2),
        "write_s": round(statistics.median(r["write_s"] for r in rows), 2),
        "aiclk_med": statistics.median(clk) if clk else None,
        "aiclk_min": min(clk_min) if clk_min else None,
        "digests": {str(r.get("seed")): r.get("digest") for r in rows},
        "heads_on_card": rows[0].get("heads_on_card"),
        "trunk_passes": rows[0].get("trunk_passes_counted"),
        "decoded": rows[0].get("decoded_counted"),
    }


def digest_match(a, b):
    """'exact', 'differs' or 'no overlap' for two arms' warm digests on shared seeds."""
    shared = set(a["digests"]) & set(b["digests"])
    if not shared:
        return "no overlap"
    return "exact" if all(a["digests"][s] == b["digests"][s] for s in shared) else "differs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--json", default=None)
    ap.add_argument("--base", default=None, help="arm name the speedup column is against")
    ap.add_argument("--target-dps", type=float, default=None, help="dps that clears the row's bar")
    a = ap.parse_args()

    root = Path(a.out_dir)
    arms = [x for x in (arm(d) for d in sorted(root.glob("fair_*")) if d.is_dir()) if x]
    if not arms:
        print(f"no warm batches under {root}")
        return
    base = next((x for x in arms if x["name"] == a.base), None) if a.base else None

    print(f"{'arm':34s} {'dps med':>9s} {'max':>9s} {'s/design':>9s} {'write':>6s} "
          f"{'AICLK':>11s} {'vs base':>8s} {'vs bar':>8s}")
    for x in arms:
        clk = f"{x['aiclk_med']}/{x['aiclk_min']}" if x["aiclk_med"] else "n/a"
        sp = f"{x['dps_med'] / base['dps_med']:.4f}x" if base and base["dps_med"] else ""
        bar = f"{x['dps_med'] / a.target_dps:.3f}" if a.target_dps else ""
        s_per = x["design_s"] / (x["batch"] or 1)
        print(f"{x['name']:34s} {x['dps_med']:9.5f} {x['dps_max']:9.5f} {s_per:9.3f} "
              f"{x['write_s']:6.2f} {clk:>11s} {sp:>8s} {bar:>8s}")
        if x["aiclk_min"] and x["aiclk_min"] < 1200:
            print(f"{'':34s} ARTIFACT: AICLK fell to {x['aiclk_min']} MHz (< 1200), not a clean reading")

    print("\ndigest pairs (same size/batch/lane):")
    by_cell = {}
    for x in arms:
        by_cell.setdefault((x["size"], x["batch"], x["lane_width"]), []).append(x)
    pairs = []
    for cell, xs in sorted(by_cell.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1] or 0)):
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                m = digest_match(xs[i], xs[j])
                pairs.append({"cell": list(cell), "a": xs[i]["name"], "b": xs[j]["name"], "match": m})
                print(f"  {cell}  {xs[i]['name']} vs {xs[j]['name']}: {m}")
    if not pairs:
        print("  (no two arms share a cell)")

    if a.json:
        Path(a.json).write_text(json.dumps(
            {"out_dir": str(root), "arms": arms, "digest_pairs": pairs,
             "base": a.base, "target_dps": a.target_dps}, indent=1))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
