"""rfn-grade2: read the repeat set that classifies the one 0.021 A event at 336 b4 (D-rfn-115).

    python3 perf/rfd4/grade/repeat_read.py [--json state/rfn/grade2/repeat-b4.json]

`submit_ab.sh ... PARTS=b ONLY=L|B` queues one run a cell on the .108 pool: seeds 1110-1113 at --batch 4, both
Wormhole levers on (arms rq*) or off (arms rqb*). A run is 16 design digests. Each is compared with the majority
digests of the first read (the `both` and `off` runs already in the json); a run that differs anywhere is a split.
Rewrites the json's `repeatset` key and prints one line: runs read and splits per arm. Exit 3 on a split.
"""
import argparse
import ast
import collections
import json
import pathlib
import subprocess
import sys

BOX = "ubuntu@172.16.102.108"
SEEDS = ("1110", "1111", "1112", "1113")
REMOTE = r'''
cd ~/spd/rfn-grade2/out
for d in rq*-b; do [ -f $d/done ] && { echo "@ $d $(cat $d/chip)"; cat $d/runs.jsonl; }; done; true
'''


def majority(runs):
    """The digest list most runs give, per seed."""
    return {s: ast.literal_eval(collections.Counter(str(r["digests"][s]) for r in runs).most_common(1)[0][0])
            for s in SEEDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="/home/moritz/.coworker/state/rfn/grade2/repeat-b4.json")
    a = ap.parse_args()
    path = pathlib.Path(a.json)
    doc = json.loads(path.read_text())
    want = {"on": majority(doc["both"]["runs"]), "off": majority(doc["off"]["runs"])}
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=40", BOX, REMOTE],
                         capture_output=True, text=True, timeout=120, check=True).stdout
    runs, cur = [], None
    for ln in out.splitlines():
        if ln.startswith("@ "):
            _, d, chip = ln.split()
            cur = {"arm": d[:-2], "levers": "off" if d.startswith("rqb") else "on", "chip": chip, "digests": {}}
            runs.append(cur)
        elif ln.startswith("{"):
            r = json.loads(ln)
            if r.get("kind") == "warm" and r.get("phase") == "measure":
                cur["digests"][str(r["seed"])] = r["design_digests"]
                cur["t"], cur["aiclk_mhz"] = r["t"], r["aiclk_mhz"]
    for r in runs:
        r["differs"] = [f"{s}:{k}" for s in SEEDS for k, (x, y) in
                        enumerate(zip(r["digests"].get(s, [None] * 4), want[r["levers"]][s])) if x != y]
    n = {k: sum(r["levers"] == k for r in runs) for k in ("on", "off")}
    split = {k: sum(r["levers"] == k and bool(r["differs"]) for r in runs) for k in ("on", "off")}
    doc["repeatset"] = {"asked": "D-rfn-115: 20 runs both levers on, 10 off, 336 b4, seeds 1110-1113, digests only",
                        "tree": "main 414e47d8ce, TT_BIO_LEVERS=+trimul_t1b8_near+pair_recycle for the on arm",
                        "compared_with": "the majority digests of the both and off runs above (tree tstk52f9693934)",
                        "runs_read": n, "runs_split": split, "runs": runs}
    path.write_text(json.dumps(doc, indent=1))
    print(f"on {n['on']} runs, {split['on']} split; off {n['off']} runs, {split['off']} split")
    sys.exit(3 if split["on"] or split["off"] else 0)


if __name__ == "__main__":
    main()
