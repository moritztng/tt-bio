#!/usr/bin/env python3
"""Read the `dit_sp` / plain-lo functional and multi-size OOM smoke."""
from __future__ import annotations
import json, sys
from pathlib import Path

ARMS = ("n0", "sphi", "lo", "splo", "sp", "sizesA_lo", "sizesA_sp", "sizesB_lo", "sizesB_sp", "sizesA", "sizesB")


def recs(d: Path):
    for arm in ARMS:
        f = d / arm / "bench.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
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
    print(f"{'arm':>10} {'input':>12} {'kind':>5} {'chip':>4} {'fold_s':>8} {'aiclk med/min':>14} "
          f"{'digest':>18} finite")
    for r in rs:
        clk = r.get("aiclk") or {}
        c = next(iter(clk.values()), {}) if isinstance(clk, dict) else {}
        med, mn = c.get("median"), c.get("min")
        print(f"{r['_arm']:>10} {str(r.get('input')):>12} {str(r.get('kind')):>5} {str(r.get('chip', '-')):>4} "
              f"{r.get('fold_s', float('nan')):>8.3f} {str(med)+'/'+str(mn):>14} "
              f"{str(r.get('digest'))[:18]:>18} {r.get('finite')}")

    def dig(arm, inp="9TH6_512", kind="warm"):
        return [r.get("digest") for r in rs
                if r["_arm"] == arm and r.get("input") == inp and r.get("kind") == kind]

    print()
    n0, sphi = dig("n0"), dig("sphi")
    if n0 and sphi:
        print(f"GATE  forced-hi vs n0 (chip 6): {'BIT-EXACT, no contamination' if n0 == sphi else 'DIFFERS'}")
        print(f"      n0={n0} sphi={sphi}")
    lo, splo, sp = dig("lo"), dig("splo"), dig("sp")
    if lo and splo:
        print(f"CHECK lo vs splo (chip 7): {'BIT-EXACT' if lo == splo else 'DIFFERS'} (lo={lo} splo={splo})")
    if lo and sp:
        print(f"CHECK lo vs sp   (chip 7/15): {'BIT-EXACT' if lo == sp else 'DIFFERS'} (lo={lo} sp={sp})")

    for pair, inps in ((("sizesA_lo", "sizesA_sp"), ("l256", "9TH6_512")),
                       (("sizesB_lo", "sizesB_sp"), ("l1024", "l1536"))):
        for inp in inps:
            a, b = dig(pair[0], inp, "warm"), dig(pair[1], inp, "warm")
            if a or b:
                print(f"SIZE  {inp:8s} {pair[0]}={a} {pair[1]}={b} match={a == b and bool(a)}")

    sizes = sorted({(r["_arm"], r.get("input"), r.get("finite")) for r in rs if r["_arm"].startswith("sizes")})
    print(f"\nmulti-size folds: {sizes or 'none finished'}")
    bad = [r for r in rs if r.get("finite") is False]
    print(f"non-finite folds: {len(bad)}")
    for arm in ARMS:
        st = d / arm / "status"
        if st.exists():
            print(f"  {arm}: {st.read_text().strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
