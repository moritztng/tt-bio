#!/usr/bin/env python3
"""One line per bisect config: pLDDT and the coordinate digest of the fold, against main's reading.

A lever whose row sits at main's pLDDT is innocent on this input; the one that drops it is the site
that broke the 44-fold grade.
"""
import argparse
import json
from pathlib import Path


def rows(run: Path):
    for d in sorted(p.parent for p in run.glob("*/bench.jsonl")):
        reps = [json.loads(l) for l in (d / "bench.jsonl").read_text().splitlines()]
        reps = [r for r in reps if r.get("ev") == "rep"]
        if not reps:
            continue
        r = reps[-1]
        clk = max((v["median"] for v in r["aiclk"].values()), default=0)
        yield dict(config=d.name, input=r["input"], plddt=r["metrics"]["plddt"],
                   ptm=r["metrics"]["ptm"], digest=r["digest"], fold_s=round(r["fold_s"], 2),
                   aiclk=clk, kind=r["kind"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ref-plddt", type=float, default=None, help="main's pLDDT on the same input/seed")
    a = ap.parse_args()
    for r in rows(Path(a.run)):
        d = "" if a.ref_plddt is None else f" dplddt {r['plddt'] - a.ref_plddt:+.5f}"
        print(f"{r['config']:<10} {r['input']} plddt {r['plddt']:.5f}{d} ptm {r['ptm']:.4f} "
              f"digest {r['digest']} fold {r['fold_s']}s @ {r['aiclk']} MHz ({r['kind']})")


if __name__ == "__main__":
    main()
