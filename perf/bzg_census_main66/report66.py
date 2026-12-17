#!/usr/bin/env python3
"""Rank the B=8 census by device ms/fold AND J/fold, with the owning row named.

Reads one or more `opburn.py --arms fold,ops,burn` JSONs and prints the markdown table that goes
into `state/bzg/CENSUSMAIN66.md`: per op site the synced ms/fold, the sustained burn power and
clock, mJ/call, J/fold (mJ/call x calls/fold) and the time the op loses to the power cap
(ms/fold x (1 - AICLK/1350)), plus the row that owns it.

Usage: report66.py out/m66_c0.json [out/m66_c2.json ...] [--top 15]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Who owns each op site (state/bzg/BOARD.md pass 67). First match wins.
OWNERS: list[tuple[str, str]] = [
    (r"trimul_tail\._t1_launches", "kl-t1 (T1)"),
    (r"triatt_sdpa_tail\.sdpa_tail", "kl-sdpa2"),
    (r"trimul_tail\.fused_tail_ln", "CLOSED kl-t2 (T2 z-gate FAIL)"),
    (r"bmm_res\.", "kl-bres"),
    (r"pair_swiglu_ws\.|pair_ln\.", "census-main64 (pair_trans_pb)"),
    (r"permute_back_pk|_transition_linear|_s_residual|sdpa_generic|_attend_pair|TrunkRecycle|pair_weighted", "kl-tail"),
    (r"dit_|atom_|AtomDiff|diffusion", "kl-diff4 / kl-atomdit"),
    (r"trimul_tail\.alloc|triatt_ln\.<lambda>|triatt_ln\._lcf", "sync-floor artifact"),
    (r"triatt_ln\.", "UNOWNED (triatt_ln, KLTRIATTLN shipped)"),
]


def owner(op: str) -> str:
    for pat, who in OWNERS:
        if re.search(pat, op):
            return who
    return "UNOWNED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()

    runs = [json.loads(Path(p).read_text()) for p in a.jsons]
    for r, p in zip(runs, a.jsons):
        f = r.get("fold", {})
        print(f"\n## {Path(p).name} chip {r['chip']} git {r.get('git')} B={r['B']}")
        print(f"plain cold {r.get('cold_s')} s / warm {r.get('warm_s')} s per B=8 batch; "
              f"idle {r.get('idle', {}).get('W_mean')} W at {r.get('idle', {}).get('aiclk_med')} MHz")
        if f:
            al = f.get("all", {})
            print(f"fold arm: **{f['s_per_fold']} s/fold**, {al.get('W_mean')} W mean "
                  f"(p90 {al.get('W_p90')}, {100 * al.get('frac_above_pmax', 0):.0f} % of samples over "
                  f"{r['limits']['power1_max_W']} W), AICLK med {al.get('aiclk_med')}, {al.get('J')} J/fold, "
                  f"T max {al.get('T_max')} C")
            print("\n| stage | s/fold | W mean | AICLK med | J/fold | throttle tax s/fold |")
            print("|---|---:|---:|---:|---:|---:|")
            for k, v in sorted(f["stages"].items(), key=lambda kv: -kv[1].get("s_per_fold", 0)):
                if not v.get("n"):
                    continue
                s = v.get("s_per_fold")
                tax = round(s * (1 - v["aiclk_med"] / 1350), 3) if s else ""
                print(f"| {k} | {s} | {v['W_mean']} | {v['aiclk_med']} | {v.get('J')} | {tax} |")

        burns = {b["op"]: b for b in r.get("burn", []) if "error" not in b}
        rows = r.get("ops", {}).get("rows", [])
        print(f"\nsynced op total {r.get('ops', {}).get('total_ms_per_fold')} ms/fold "
              f"(sync-inflated; the fold arm's wall is the real one)")
        print("\n| # | op site | n/fold | ms/call | ms/fold | sustained W | AICLK | mJ/call | J/fold | "
              "throttle ms/fold | owner |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for i, row in enumerate(rows[: a.top], 1):
            b = burns.get(row["op"], {})
            jf = round(b["mJ_per_call"] * row["n_per_fold"] / 1e3, 1) if b.get("mJ_per_call") else ""
            print(f"| {i} | `{row['op']}` | {row['n_per_fold']:g} | {row['ms_per_call']} | "
                  f"{row['ms_per_fold']} | {b.get('W_mean', '')} | {b.get('aiclk_med', '')} | "
                  f"{b.get('mJ_per_call', '')} | {jf} | {b.get('throttle_ms_per_fold', '')} | {owner(row['op'])} |")

        if burns:
            print("\nRanked by J/fold (the power-cap currency):\n")
            print("| op site | J/fold | ms/fold | sustained W | AICLK | owner |")
            print("|---|---:|---:|---:|---:|---|")
            byj = []
            for row in rows:
                b = burns.get(row["op"])
                if b and b.get("mJ_per_call"):
                    byj.append((b["mJ_per_call"] * row["n_per_fold"] / 1e3, row, b))
            for j, row, b in sorted(byj, reverse=True)[: a.top]:
                print(f"| `{row['op']}` | {j:.1f} | {row['ms_per_fold']} | {b['W_mean']} | "
                      f"{b['aiclk_med']} | {owner(row['op'])} |")
        if r.get("burn_missed"):
            print(f"\nburn missed: {r['burn_missed']}")
        if r.get("burn_fold_error"):
            print(f"\nburn fold error: {r['burn_fold_error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
