#!/usr/bin/env python3
"""Pool the paired step_bubble readings into one price for the atom-side low-fidelity arms (ah2, alf) at B=8.

Every diffusion step costs the same, so a step-scoped switch at step K keeps K/200 of whatever the
full-schedule delta is. This prints that full-schedule delta (the ceiling of the class) three ways:
pure device replay (the physics), whole warm fold (what a user sees), and replay normalised to a common
AICLK (so a leg that happened to clock higher is not read as a lever win).
"""
from __future__ import annotations
import json, statistics, sys
from pathlib import Path

REF_CLK = 1350.0


def rows(d: Path):
    for f in sorted(d.glob("p*_*.json")):
        j = json.loads(f.read_text())
        leg, arm, chip = f.stem.split("_")
        r, fo = j.get("replay"), j.get("fold", {})
        if not r:
            continue
        yield dict(chip=int(chip[1:]), leg=int(leg[1:]), arm=arm,
                   ms=r["ms_per_step"], clk=fo.get("clk_aiclk_med"),
                   fold=round(j["warm_s"] / j["B"], 4), fclk=fo.get("clk_aiclk_min"),
                   step_ms=fo.get("step_ms_med"), bub=j.get("bubble_s_per_fold"))


def main(d="out"):
    rs = list(rows(Path(d)))
    if not rs:
        print("no finished readings yet")
        return 1
    print(f"{'chip':>4} {'leg':>3} {'arm':>3} {'replay ms/step':>14} {'fold clk':>8} "
          f"{'s/fold(replay)':>14} {'warm s/fold':>12} {'clk min':>8} {'bubble s/f':>10}")
    for r in rs:
        print(f"{r['chip']:>4} {r['leg']:>3} {r['arm']:>3} {r['ms']:>14.3f} {str(r['clk']):>6} "
              f"{r['ms'] * 200 / 8 / 1e3:>14.4f} {str(r['fold']):>12} {str(r['fclk']):>8} {str(r['bub']):>10}")

    def pool(key, scale):
        out = {}
        for arm in ("n0", "ah2", "alf"):
            v = [r[key] * scale for r in rs if r["arm"] == arm and r[key] is not None]
            if v:
                out[arm] = v
        return out

    for label, key, scale in (("replay s/fold", "ms", 200 / 8 / 1e3), ("warm fold s/fold", "fold", 1.0)):
        p = pool(key, scale)
        if "n0" not in p:
            continue
        base = statistics.median(p["n0"])
        print(f"\n{label}: n0 median {base:.4f} (n={len(p['n0'])}, spread "
              f"{max(p['n0']) - min(p['n0']):.4f})")
        for arm, v in p.items():
            if arm == "n0":
                continue
            m = statistics.median(v)
            print(f"  {arm}: median {m:.4f} (n={len(v)}, spread {max(v) - min(v):.4f})  "
                  f"delta {m - base:+.4f} s/fold")

    # clock-normalised replay: a leg that clocked higher did less work per MHz, not per lever
    n = {}
    for r in rs:
        if r["clk"]:
            n.setdefault(r["arm"], []).append(r["ms"] * r["clk"] / REF_CLK * 200 / 8 / 1e3)
    if "n0" in n:
        base = statistics.median(n["n0"])
        print(f"\nreplay s/fold normalised to {REF_CLK:.0f} MHz: n0 {base:.4f}")
        for arm, v in n.items():
            if arm != "n0":
                print(f"  {arm}: {statistics.median(v):.4f}  delta {statistics.median(v) - base:+.4f} s/fold")

    # per-chip pairs, the order-balanced reading
    print("\nper-chip paired (same chip, legs in launch order):")
    for c in sorted({r["chip"] for r in rs}):
        legs = sorted([r for r in rs if r["chip"] == c], key=lambda r: r["leg"])
        s = "  ".join(f"{r['arm']}:{r['ms'] * 200 / 8 / 1e3:.4f}@{r['clk']}" for r in legs)
        n0s = [r["ms"] for r in legs if r["arm"] == "n0"]
        ds = []
        for arm in sorted({r["arm"] for r in legs} - {"n0"}):
            los = [r["ms"] for r in legs if r["arm"] == arm]
            if los and n0s:
                ds.append(f"{arm} {(statistics.median(los) - statistics.median(n0s)) * 200 / 8 / 1e3:+.4f}")
        print(f"  chip {c:>2}: {s}   delta " + ", ".join(ds) + " s/fold")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
