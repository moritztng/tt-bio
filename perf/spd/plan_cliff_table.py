"""Phase x bucket table from a per-bucket fold sweep, each cell against the fit through its neighbours.

Reads result.json files written by perf/of3_4xpd/xmodel_ab.py --phases (one fold per 32-token bucket) and
prints, per model and phase, the best warm seconds at each bucket and the ratio to the geometric mean of the
two neighbouring buckets (exact for any power law in the token count). A cliff is a ratio >= --bar.

    python perf/spd/plan_cliff_table.py OUT_DIR [--bar 1.3] [--json table.json]
"""
import argparse, glob, json, math, os, sys


def load(root):
    t = {}
    for p in sorted(glob.glob(os.path.join(root, "*", "result.json"))):
        d = json.load(open(p))
        warm = d.get("folds") or []
        if not warm:
            continue
        cell = {"fold": min(f["fold_s"] for f in warm), "aiclk": min(f["aiclk"]["median"] for f in warm),
                "aiclk_min": min(f["aiclk"]["min"] for f in warm)}
        for k in warm[0].get("phases", {}):
            cell[k.split(".")[-1].replace("__call__", k.split(".")[0])] = min(f["phases"][k] for f in warm)
        t.setdefault(d["model"], {})[d["size"]] = cell
    return t


def ratios(col):
    """{size: t / sqrt(t_prev * t_next)} for every interior bucket of a {size: seconds} column."""
    s = sorted(col)
    return {n: col[n] / math.sqrt(col[a] * col[b]) for a, n, b in zip(s, s[1:], s[2:])
            if col[a] > 0 and col[b] > 0 and n - a == b - n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--bar", type=float, default=1.3)
    ap.add_argument("--show", type=float, default=1.05, help="list every cell at or above this ratio")
    ap.add_argument("--json")
    a = ap.parse_args()
    t = load(a.root)
    out = {}
    for model, rows in t.items():
        sizes = sorted(rows)
        phases = [k for k in rows[sizes[0]] if k not in ("aiclk", "aiclk_min")]
        print(f"\n== {model}: {len(sizes)} buckets {sizes[0]}-{sizes[-1]}, AICLK median "
              f"{min(r['aiclk'] for r in rows.values())}-{max(r['aiclk'] for r in rows.values())} MHz, "
              f"in-fold min {min(r['aiclk_min'] for r in rows.values())}")
        print("size " + " ".join(f"{p[:14]:>14}" for p in phases))
        rr = {p: ratios({n: rows[n][p] for n in sizes if p in rows[n]}) for p in phases}
        for n in sizes:
            print(f"{n:4d} " + " ".join(
                f"{rows[n].get(p, float('nan')):8.3f}{('%5.2f' % rr[p][n]) if n in rr[p] else '     '}"
                + ("*" if rr[p].get(n, 0) >= a.bar else " ") for p in phases))
        flagged = sorted(((r, p, n) for p in phases for n, r in rr[p].items() if r >= a.show), reverse=True)
        print(f"cells >= {a.show}x the neighbour fit (>= {a.bar} is a cliff):")
        for r, p, n in flagged:
            print(f"  {p:28s} {n:5d}  {r:.3f}x  {rows[n][p]:.3f} s  ({rows[n][p] - rows[n][p] / r:+.3f} s of a {rows[n]['fold']:.1f} s fold)")
        out[model] = {"rows": rows, "ratios": rr}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
