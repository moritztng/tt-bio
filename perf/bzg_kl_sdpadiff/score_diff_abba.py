#!/usr/bin/env python3
"""Pool the diffusion-stage ABBA legs of the dit_bias8 run across chips.

Reads leg JSONs (one per fold leg, written by ab_b8_fold.py --mode abba) from one or
more <name>_legs directories and reports, per chip and pooled, the paired A-B delta of
the diffusion rollout wall and of the whole fold, with the AICLK of every leg beside it.
"""
import argparse, json, re, statistics as st
from pathlib import Path

LEG = re.compile(r"leg(\d+)_p(\d+)_([AB])\.json$")


def legs(d: Path):
    out = {}
    for f in sorted(d.glob("leg*_p*_[AB].json")):
        m = LEG.search(f.name)
        if not m:
            continue
        leg, pair, arm = int(m.group(1)), int(m.group(2)), m.group(3)
        out.setdefault(pair, {})[arm] = (leg, json.loads(f.read_text()))
    return out


def clk(d):
    a = d.get("aiclk")
    if isinstance(a, dict):
        return a.get("median")
    if isinstance(a, list) and a:
        v = [x for x in a if isinstance(x, (int, float))]
        if v:
            return st.median(v)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--min-aiclk", type=float, default=1200.0)
    a = ap.parse_args()
    pooled_diff, pooled_fold, pooled_j, digests, dropped = [], [], [], {}, 0
    for d in a.dirs:
        p = Path(d)
        rows = legs(p)
        dd, fd = [], []
        for pair in sorted(rows):
            r = rows[pair]
            if "A" not in r or "B" not in r:
                continue
            A, B = r["A"][1], r["B"][1]
            ca, cb = clk(A), clk(B)
            if ca is not None and cb is not None and min(ca, cb) < a.min_aiclk:
                dropped += 1
                print(f"  {p.name} pair {pair}: DROPPED, AICLK {ca:.0f}/{cb:.0f} below {a.min_aiclk:.0f}")
                continue
            ddl = B["diff_s_per_fold"] - A["diff_s_per_fold"]
            fdl = B["s_per_fold"] - A["s_per_fold"]
            dd.append(ddl); fd.append(fdl)
            pooled_j.append(B["j_per_fold"] - A["j_per_fold"])
            for arm, x in (("A", A), ("B", B)):
                digests.setdefault(arm, set()).add(x["coords_digest"])
            cs = f"{ca:.0f}/{cb:.0f}" if ca is not None and cb is not None else "n/a"
            print(f"  {p.name} pair {pair}: diff {A['diff_s_per_fold']:.4f} -> {B['diff_s_per_fold']:.4f} "
                  f"({ddl:+.4f})  fold {fdl:+.4f}  AICLK {cs}")
        if dd:
            print(f"{p.name}: {len(dd)} pairs, diffusion median {st.median(dd):+.4f}, fold median {st.median(fd):+.4f}")
        pooled_diff += dd; pooled_fold += fd
    print()
    if pooled_diff:
        print(f"POOLED {len(pooled_diff)} pairs ({dropped} dropped on clock)")
        print(f"  diffusion stage s/fold delta: median {st.median(pooled_diff):+.4f}, "
              f"mean {st.fmean(pooled_diff):+.4f}, negative {sum(1 for x in pooled_diff if x < 0)}/{len(pooled_diff)}")
        print(f"  whole fold    s/fold delta: median {st.median(pooled_fold):+.4f}, "
              f"mean {st.fmean(pooled_fold):+.4f}, negative {sum(1 for x in pooled_fold if x < 0)}/{len(pooled_fold)}")
        print(f"  J/fold delta: median {st.median(pooled_j):+.1f}")
        if len(pooled_diff) > 1:
            sd = st.stdev(pooled_diff)
            print(f"  diffusion sd {sd:.4f}, 95 % CI on the median "
                  f"+-{1.96 * sd / len(pooled_diff) ** 0.5:.4f}")
    for arm in sorted(digests):
        print(f"  arm {arm} coords digests: {sorted(digests[arm])}")


main()
