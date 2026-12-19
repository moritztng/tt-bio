#!/usr/bin/env python3
"""Summarise batch_solo_panel.py outputs (law 1219t): per target and arm, how far a
B=4 batched fold moves the structure away from the same target folded alone.

Usage: bsp_summary.py <dir with c*.json> [--bar 0.60]
"""
import argparse
import glob
import json
import os


def arm_of(path):
    name = os.path.basename(path)[:-5]
    chip, _, arm = name.partition(".")
    return chip, ("near" if arm.endswith("near") else "main")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--bar", type=float, default=0.60)
    a = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(a.dir, "c*.json"))):
        try:
            d = json.load(open(path))
        except Exception as e:
            print(f"SKIP {os.path.basename(path)}: {e}")
            continue
        chip, arm = arm_of(path)
        for r in d.get("results", []):
            cmps = r.get("per_structure") or {}
            if not cmps:
                raise SystemExit(f"{path}: result for {r.get('target')} has no "
                                 "per_structure block; refusing to summarise nothing")
            worst = 0.0
            worst_key = None
            dig_eq = True
            finite = True
            for k, v in cmps.items():
                if not isinstance(v, dict) or "aligned_rmsd_A" not in v:
                    continue
                val = float(v["aligned_rmsd_A"])
                if val > worst:
                    worst, worst_key = val, k
                dg = v.get("digest") or []
                if len(dg) == 2 and dg[0] != dg[1]:
                    dig_eq = False
                finite = finite and bool(v.get("finite", True))
            own = r.get("worst_aligned_rmsd_A")
            if own is not None and abs(float(own) - worst) > 1e-9:
                raise SystemExit(f"{path}: {r['target']} harness worst {own} != recomputed {worst}")
            rows.append(dict(chip=chip, arm=arm, target=r["target"], worst=worst,
                             where=worst_key, dig_eq=dig_eq, finite=finite,
                             solo=r.get("solo_wall_s"), batch=r.get("batch_wall_s"),
                             n=len([k for k, v in cmps.items() if isinstance(v, dict)])))

    rows.sort(key=lambda r: (r["arm"], r["target"], r["chip"]))
    print(f"{'arm':5} {'target':11} {'chip':>4} {'n':>3} {'worstRMSD_A':>12} {'where':>6} "
          f"{'digests':>8} {'solo_s':>8} {'batch_s':>8}")
    for r in rows:
        print(f"{r['arm']:5} {r['target']:11} {r['chip']:>4} {r['n']:>3} {r['worst']:12.4f} "
              f"{str(r['where']):>6} {'EQ' if r['dig_eq'] else 'DIFF':>8} "
              f"{(r['solo'] or 0):8.1f} {(r['batch'] or 0):8.1f}")

    for arm in ("main", "near"):
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        over = [r for r in sub if r["worst"] > a.bar]
        bad = [r for r in sub if not r["dig_eq"]]
        nf = [r for r in sub if not r["finite"]]
        tgts = sorted({r["target"] for r in sub})
        print(f"\n[{arm}] {len(sub)} legs over {len(tgts)} targets: "
              f"worst {max(r['worst'] for r in sub):.4f} A, bar {a.bar} A, "
              f"{len(over)} over bar, {len(bad)} with a digest difference, {len(nf)} non-finite")
        print(f"[{arm}] targets: {' '.join(tgts)}")
        for r in over:
            print(f"[{arm}] OVER BAR {r['target']} c{r['chip']} {r['worst']:.4f} A at {r['where']}")


if __name__ == "__main__":
    main()
