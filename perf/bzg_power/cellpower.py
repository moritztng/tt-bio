#!/usr/bin/env python3
"""Join a cell1 JSON (block t0/t1, unix time) with its powersample.py TSV.

    python cellpower.py out/pw65_c0.json out/pw65_c0.power.tsv [--pmax 130]

Per steady block and over the whole steady window: mean/p90/max W, share of samples above
power1_max, AICLK median, mean current, max temp, mean vcore. Then the binding-limit read:
AICLK median at each power decile, so a cap shows up as the clock falling while W sits at a ceiling.
"""
import argparse
import json
import statistics


def load(tsv):
    rows = []
    for ln in open(tsv).read().splitlines()[1:]:
        f = ln.split("\t")
        if len(f) == 7:
            rows.append((float(f[0]), int(f[2]), float(f[3]), float(f[4]), float(f[5]), int(f[6])))
    return rows


def summ(rs, pmax):
    W = [r[2] for r in rs]; A = [r[1] for r in rs]
    return dict(n=len(rs), W_mean=round(statistics.fmean(W), 1), W_p90=sorted(W)[int(.9 * (len(W) - 1))],
                W_max=max(W), frac_above=round(sum(w > pmax for w in W) / len(W), 3),
                aiclk_med=statistics.median(A), aiclk_p10=sorted(A)[int(.1 * (len(A) - 1))],
                frac_1350=round(sum(a >= 1350 for a in A) / len(A), 3),
                I_mean=round(statistics.fmean(r[3] for r in rs), 1), I_max=max(r[3] for r in rs),
                T_max=max(r[4] for r in rs), V_mean=round(statistics.fmean(r[5] for r in rs), 1),
                V_min=min(r[5] for r in rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell_json"); ap.add_argument("tsv"); ap.add_argument("--pmax", type=float, default=130.0)
    a = ap.parse_args()
    c = json.load(open(a.cell_json)); rows = load(a.tsv)
    res = {"chip": c["chip"], "blocks": []}
    win = []
    for b in c["blocks"]:
        rs = [r for r in rows if b["t0"] <= r[0] < b["t1"]]
        win += rs
        res["blocks"].append(dict(s_per_fold=b["s_per_fold"], aiclk_cell=b.get("aiclk_median"), **summ(rs, a.pmax)))
    res["steady"] = summ(win, a.pmax)
    res["steady"]["s_per_fold_eff"] = c.get("summary", {}).get("effective_s_per_fold") or round(
        sum(b["wall_s"] for b in c["blocks"]) / sum(b["folds"] for b in c["blocks"]), 4)
    W = sorted(win, key=lambda r: r[2]); k = len(W) // 10
    res["by_power_decile"] = [dict(W_lo=W[i * k][2], W_hi=W[min((i + 1) * k, len(W)) - 1][2],
                                   aiclk_med=statistics.median(r[1] for r in W[i * k:(i + 1) * k]),
                                   V_mean=round(statistics.fmean(r[5] for r in W[i * k:(i + 1) * k]), 1))
                              for i in range(10)] if k else []
    A = sorted(win, key=lambda r: r[1])
    res["by_aiclk"] = {}
    for clk in sorted({r[1] for r in win}):
        rs = [r for r in win if r[1] == clk]
        if len(rs) >= 0.01 * len(win):
            res["by_aiclk"][clk] = dict(frac=round(len(rs) / len(win), 3), W_mean=round(statistics.fmean(r[2] for r in rs), 1),
                                        I_mean=round(statistics.fmean(r[3] for r in rs), 1), T_mean=round(statistics.fmean(r[4] for r in rs), 1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
