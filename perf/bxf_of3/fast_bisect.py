#!/usr/bin/env python3
"""Which --fast lever puts the batched OpenFold3 fold 5.44 A from the solo fold? (bxf-of3)

Normal mode passes the batch-independence gate at 0.226 A and fast fails at 5.439 A, so the
defect lives in the levers fast adds. OpenFold3's normal set is a SUBSET of its fast set, so the
suspect space is exactly the 18 names in `FAST_LEVERS - NORMAL_LEVERS`, read from the tree here
rather than hardcoded.

Binary search, not one-at-a-time: a leg removes HALF the live candidates and the half that fixes
the batch holds the culprit. Eight legs instead of eighteen, and the two controls at the ends make
the premise falsifiable (stock fast must fail, all-18-removed must pass).

Every spec opens with a sign, so it edits the model's OWN served set. `fast-x` would expand the
global 64-name set instead, which is how the 12-19T04:07Z ablation lane read five bit-exact legs
that meant nothing: four of its removals named levers the global set never held.

Usage: nohup python3 perf/bxf_of3/fast_bisect.py --card 1 --tree <land> &
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BAR_A = 0.60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="1")
    ap.add_argument("--tree", type=Path, default=Path("/home/ttuser/.coworker/wt/bxf-of3-land"))
    ap.add_argument("--wt", type=Path, default=Path("/home/ttuser/.coworker/wt/bxf-of3"))
    ap.add_argument("--py", default="/home/ttuser/tt-bio-dev/env/bin/python3")
    ap.add_argument("--data", type=Path, default=Path("/home/ttuser/spd-data"))
    ap.add_argument("--x", default="28VJ_512")
    ap.add_argument("--mate", default="9DBP_512")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    out = a.wt / "artifacts/bxf-of3/fastbisect1219"
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "ledger.txt"

    sys.path.insert(0, str(a.tree))
    from tt_bio import openfold3_fold as O
    # The SERVED sets on Blackhole are the model's own pair, not the module-level ones: BH fast
    # drops trimul_t2cm and adds the BH trunk, ws_lut2 and dit_hifi2.
    bh_normal, bh_fast = (set(x) for x in O.BH_MODEL_LEVERS["openfold3"])
    # The delta is not one-sided: BH fast holds 16 levers normal does not, and LACKS 4 that normal
    # has. An item is one edit, `-name` or `+name`; applying all 20 turns the fast set into the
    # normal set exactly, which is the control at the far end.
    cands = ([("-", n) for n in sorted(bh_fast - bh_normal)]
             + [("+", n) for n in sorted(bh_normal - bh_fast)])

    rec = {"tree": str(a.tree), "card": a.card, "x": a.x, "mate": a.mate, "bar_A": BAR_A,
           "candidates": [f"{op}{n}" for op, n in cands], "legs": [],
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def log(msg):
        with ledger.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n")

    def leg(tag, removed):
        """Run one lever spec; True when the batched fold comes back inside the bar."""
        spec = "".join(f"{op}{n}" for op, n in removed)
        env = dict(os.environ, TT_VISIBLE_DEVICES=a.card, TT_BIO_LEASE_CARDS=a.card,
                   TT_BIO_LEASE_HOLDER="worker:bxf-of3", PYTHONPATH="",
                   TT_METAL_CACHE=str(a.tree / f".metal-cache-c{a.card}"),
                   OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
                   OF3_ATOM_PAD_NP="1", OF3_ATOM_BUCKET="8")
        # No spec means the served set itself: TT_BIO_LEVERS must be ABSENT, not empty.
        env.pop("TT_BIO_LEVERS", None)
        if spec:
            env["TT_BIO_LEVERS"] = spec
        j = out / f"{tag}.json"
        log(f"start {tag} spec={spec or '(served set)'}")
        t0 = time.time()
        with (out / f"{tag}.log").open("w") as lf:
            rc = subprocess.call([a.py, str(a.wt / "perf/bxf_of3/batch_probe.py"),
                                  "--tree", str(a.tree), "--data", str(a.data),
                                  "--x", a.x, "--mate", a.mate, "--fast", "--out", str(j)],
                                 env=env, cwd=str(a.tree), stdout=lf, stderr=subprocess.STDOUT,
                                 timeout=a.timeout)
        d = json.loads(j.read_text()) if j.exists() else {}
        dev = d.get("aligned_rmsd_A")
        v = d.get("verdict")
        ok = rc == 0 and v in ("BIT-EXACT", "PASS")
        e = {"tag": tag, "edits": [f"{op}{n}" for op, n in removed], "spec": spec, "rc": rc, "verdict": v,
             "aligned_rmsd_A": dev, "wall_s": round(time.time() - t0, 1),
             "resolved": d.get("levers_resolved"), "inside_bar": ok}
        rec["legs"].append(e)
        (out / "bisect.json").write_text(json.dumps(rec, indent=1) + "\n")
        log(f"end {tag} rc={rc} {v} {dev} inside_bar={ok} {e['wall_s']}s")
        return ok

    # Controls at the ends: the search means nothing unless stock fast fails and the
    # fast-only levers removed in full passes.
    stock_ok = leg("c0-stock-fast", [])
    allrm_ok = leg("c1-normal-set", cands)
    rec["controls"] = {"stock_fast_inside_bar": stock_ok, "all_removed_inside_bar": allrm_ok}
    if stock_ok or not allrm_ok:
        rec["verdict"] = "PREMISE-MOVED"
        rec["why"] = ("stock fast is inside the bar" if stock_ok else
                      "the fast set edited into the normal set is still outside the bar, "
                      "so the cause is not the lever set")
        (out / "bisect.json").write_text(json.dumps(rec, indent=1) + "\n")
        log(f"STOP {rec['verdict']}: {rec['why']}")
        (out / "DONE").touch()
        return

    live = list(cands)
    step = 0
    while len(live) > 1:
        step += 1
        half = live[: len(live) // 2]
        if leg(f"b{step}-n{len(half)}", half):
            live = half
        else:
            live = live[len(half):]
        log(f"step {step}: {len(live)} left: {[op + n for op, n in live]}")

    culprit = live[0]
    rec["culprit"] = f"{culprit[0]}{culprit[1]}"
    rec["confirmed"] = leg("confirm-single", [culprit])
    rec["verdict"] = "NAMED" if rec["confirmed"] else "NOT-A-SINGLE-LEVER"
    (out / "bisect.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"VERDICT {rec['verdict']} culprit={rec['culprit']} confirmed={rec['confirmed']}")
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
