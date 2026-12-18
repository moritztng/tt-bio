"""Harvest the bxf-ddev2 rate cell: s/fold and s/sample per arm per sample width.

Reads artifacts/bxf-ddev2/rate33/*/bench.jsonl, groups by (width, arm), prints the warm median fold time
and the per-sample rate beside it, then the candidate/main ratio per width. Legs that never produced a warm
rep (a lost lease, a timeout) are listed by name so a missing arm is never silently a passing one.
"""
import json
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/bxf-ddev2/rate33")
cells, empty = {}, []
for f in sorted(root.glob("*/bench.jsonl")):
    m = re.match(r"(fastsweep|normcmp|base1|norm1|repair)_w(\d+)_c(\d+)_(\w+)", f.parent.name)
    if not m:
        continue
    mode, w, chip, tag = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    warm = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    warm = [r for r in warm if r.get("ev") == "rep" and r.get("kind") == "warm" and r.get("finite")]
    if not warm:
        empty.append(f.parent.name)
        continue
    arm = warm[0]["arm"]
    fs = [r["fold_s"] for r in warm]
    clk = [next(iter(r["aiclk"].values())) for r in warm if r.get("aiclk")] or [{"median": 0, "min": 0}]
    cells.setdefault((w, arm), []).append(dict(
        chip=chip, tag=tag, n=len(fs), med=statistics.median(fs),
        clk_med=statistics.median([c["median"] for c in clk]), clk_min=min(c["min"] for c in clk)))

print(f"{'w':>3} {'arm':<14} {'chip':>4} {'tag':<9} {'n':>2} {'fold_s':>8} {'s/sample':>9} {'AICLK':>10}")
best = {}
for (w, arm), legs in sorted(cells.items()):
    for L in legs:
        print(f"{w:>3} {arm:<14} {L['chip']:>4} {L['tag']:<9} {L['n']:>2} {L['med']:>8.2f} "
              f"{L['med'] / w:>9.3f} {L['clk_med']:>5.0f}/{L['clk_min']:<4.0f}")
    med = statistics.median([L["med"] for L in legs])
    best[(w, arm)] = med

print("\nper width, median over that width's legs (s/fold, s/sample):")
widths = sorted({w for w, _ in best})
arms = sorted({a for _, a in best})
for w in widths:
    row = [f"w={w:<3}"]
    for a in arms:
        if (w, a) in best:
            row.append(f"{a} {best[(w, a)]:.2f} ({best[(w, a)] / w:.3f}/s)")
    print("  " + "   ".join(row))

print("\nratios vs that width's own main arm (in-session where the legs share a chip):")
for w in widths:
    mf = best.get((w, "mainfast"))
    mn = best.get((w, "mainnormal"))
    for a in arms:
        if a in ("mainfast", "mainnormal") or (w, a) not in best:
            continue
        v = best[(w, a)]
        parts = []
        if mf:
            parts.append(f"{mf / v:.4f}x vs mainfast")
        if mn:
            parts.append(f"{mn / v:.4f}x vs mainnormal")
        print(f"  w={w:<3} {a:<14} {v:.2f} s  " + ", ".join(parts))

if empty:
    print("\nlegs with no warm rep (lost lease / timeout), NOT counted:", ", ".join(empty))
