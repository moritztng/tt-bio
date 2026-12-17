#!/usr/bin/env python3
"""Read the `dit_sp` functional smoke: one line per fold, then the three verdicts that matter.

The gate is `sphi == n0` bit-exactly on the same chip. Everything else here is description: what the
cheap arm computes, whether every size folded, and how far the switch moves the structure.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ARMS = ("n0", "sphi", "lo", "splo", "sizesA", "sizesB", "sp")


def recs(d: Path):
    for arm in ARMS:
        f = d / arm / "bench.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                # bench.py writes one record per rep plus harness lines (open, load, teardown) that
                # carry no fold: a row without a digest is not a fold and has nothing to compare.
                if r.get("digest") is None:
                    continue
                r["_arm"] = arm
                yield r


def main(d="smoke"):
    d = Path(d)
    rs = [r for r in recs(d)]
    if not rs:
        print("no finished folds yet")
        return 1
    print(f"{'arm':>6} {'input':>12} {'kind':>5} {'chip':>4} {'fold_s':>8} {'aiclk med/min':>14} "
          f"{'plddt':>7} {'iptm':>7} {'digest':>18} finite")
    for r in rs:
        clk = r.get("aiclk") or {}
        c = next(iter(clk.values()), {}) if isinstance(clk, dict) else {}
        med, mn = c.get("median"), c.get("min")
        print(f"{r['_arm']:>6} {str(r.get('input')):>12} {str(r.get('kind')):>5} {str(r.get('chip', '-')):>4} "
              f"{r.get('fold_s', float('nan')):>8.3f} {str(med)+'/'+str(mn):>14} "
              f"{str(r.get('plddt'))[:7]:>7} {str(r.get('iptm'))[:7]:>7} {str(r.get('digest'))[:18]:>18} "
              f"{r.get('finite')}")

    def dig(arm, inp="9TH6_512", kind="warm"):
        return [r.get("digest") for r in rs
                if r["_arm"] == arm and r.get("input") == inp and r.get("kind") == kind]

    print()
    n0, sphi = dig("n0"), dig("sphi")
    if n0 and sphi:
        ok = n0 == sphi
        print(f"GATE  forced-hi vs n0 (same chip 6): {'BIT-EXACT, no contamination' if ok else 'DIFFERS -- the low arm reached the full-fidelity program'}")
        print(f"      n0   {n0}\n      sphi {sphi}")
    else:
        print(f"GATE  forced-hi vs n0: incomplete (n0 {len(n0)} folds, sphi {len(sphi)} folds)")

    lo, splo = dig("lo"), dig("splo")
    if lo and splo:
        print(f"\nforced-lo vs the plain low-fidelity set (same chip 7): "
              f"{'identical' if lo == splo else 'differ, as expected: the arms share full-fidelity conditioning'}")

    sizes = sorted({(r.get("input"), r.get("finite")) for r in rs if r["_arm"].startswith("sizes")})
    print(f"\nmulti-size smoke under the lever: {sizes or 'none finished'}")
    bad = [r for r in rs if r.get("finite") is False]
    print(f"non-finite folds: {len(bad)}")
    for arm in ARMS:
        st = d / arm / "status"
        if st.exists():
            print(f"  {arm}: {st.read_text().strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
