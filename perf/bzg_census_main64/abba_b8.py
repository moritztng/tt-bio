#!/usr/bin/env python3
"""Locked 4-pair ABBA B=8 cfcb_512 timing via census_main64.py --arms plain (fresh subprocess per leg)."""
from __future__ import annotations
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CENSUS = ROOT / "perf" / "bzg_census_main64" / "census_main64.py"

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--levers", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    leg_dir = out_path.parent / (out_path.stem + "_legs")
    leg_dir.mkdir(parents=True, exist_ok=True)

    seq = []
    for p in range(a.pairs):
        seq.extend(["A", "B"] if p % 2 == 0 else ["B", "A"])

    legs = []
    for idx, arm in enumerate(seq):
        env = dict(os.environ)
        if arm == "A":
            env.pop("TT_BIO_LEVERS", None)
        else:
            env["TT_BIO_LEVERS"] = a.levers
        leg_json = leg_dir / f"leg_{idx}_{arm}.json"
        cmd = [sys.executable, str(CENSUS), "--arms", "plain", "--reps", str(a.reps), "--out", str(leg_json)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"FAIL leg {idx} {arm} rc={proc.returncode}\n{proc.stderr[-2000:]}", file=sys.stderr, flush=True)
            return proc.returncode
        d = json.loads(leg_json.read_text())
        spf = d["plain"]["s_per_fold"]
        clk = d["plain"]["aiclk"]
        la = d["plain"]["loadavg"]
        row = {"idx": idx, "arm": arm, "s_per_fold": spf, "walls_s": d["plain"]["walls_s"],
               "aiclk_med": clk.get("median"), "aiclk_min": clk.get("min"), "loadavg": la,
               "plddt": d.get("plddt"), "wall_proc_s": round(dt, 1)}
        legs.append(row)
        print(f"LEG {idx} {arm}: {spf:.4f} s/fold  aiclk_med={row['aiclk_med']}  load={la}", flush=True)

    a_vals = [r["s_per_fold"] for r in legs if r["arm"] == "A"]
    b_vals = [r["s_per_fold"] for r in legs if r["arm"] == "B"]
    pair_deltas = []
    for p in range(a.pairs):
        pair = legs[2*p : 2*p + 2]
        pa = next(r["s_per_fold"] for r in pair if r["arm"] == "A")
        pb = next(r["s_per_fold"] for r in pair if r["arm"] == "B")
        pair_deltas.append(round(pb - pa, 4))

    summary = {
        "chip": a.chip,
        "levers": a.levers,
        "pairs": a.pairs,
        "A_median_s_per_fold": round(statistics.median(a_vals), 4),
        "B_median_s_per_fold": round(statistics.median(b_vals), 4),
        "delta_median_s_per_fold": round(statistics.median(pair_deltas), 4),
        "pair_deltas": pair_deltas,
        "A_aiclk_meds": [r["aiclk_med"] for r in legs if r["arm"] == "A"],
        "B_aiclk_meds": [r["aiclk_med"] for r in legs if r["arm"] == "B"],
        "legs": legs,
    }
    out_path.write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "legs"}), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
