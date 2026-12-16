#!/usr/bin/env python3
"""Compare b8det runs: does a fold's output depend on the process or the card that ran it?

    python3 perf/bzg_b8det/compare.py out/p1_c16.json out/p2_c16.json out/p3_c17.json

Per block index and per stage (features, trunk single, trunk pair, coordinates, CIF md5) it
reports whether every run agrees fold for fold, and names the first stage and fold that moves.
Blocks are compared by index: block 0 is a fresh process's first B=8 call, blocks 1.. are steady.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

STAGES = ("feats", "s", "z", "coords", "cif_md5")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--from-block", type=int, default=0, help="first block index to judge")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs = [json.loads(Path(r).read_text()) for r in a.runs]
    ids = [f"{r['tag']}(chip {r['visible']}, pid {r['pid']})" for r in runs]
    nb = min(len(r["blocks_out"]) for r in runs)
    rep = {"runs": ids, "git": sorted({r["git"] for r in runs}),
           "width": sorted({r["width"] for r in runs}), "blocks_compared": nb, "per_block": []}

    for i in range(nb):
        recs = [r["blocks_out"][i] for r in runs]
        cell = {"block": i}
        for st in STAGES:
            vals = [tuple(x[st]) for x in recs]
            same = len(set(vals)) == 1
            cell[st] = "equal" if same else "DIFFERS"
            if not same:
                cell[f"{st}_folds"] = [k for k in range(len(vals[0]))
                                       if len({v[k] for v in vals}) > 1]
        cell["plddt_spread"] = [round(max(x["plddt"][k] for x in recs)
                                      - min(x["plddt"][k] for x in recs), 6)
                                for k in range(len(recs[0]["plddt"]))]
        rep["per_block"].append(cell)

    judged = rep["per_block"][a.from_block:]
    rep["cross_process_identical_from_block"] = a.from_block
    rep["verdict_equal"] = all(c[st] == "equal" for c in judged for st in STAGES)
    rep["first_moving_stage"] = next((f"block {c['block']} {st}" for c in rep["per_block"]
                                      for st in STAGES if c[st] != "equal"), None)
    txt = json.dumps(rep, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
