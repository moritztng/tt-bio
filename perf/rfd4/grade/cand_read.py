"""rfn-grade2: read the flip candidate's 336 b4 digest pair (rfn-land's landing check).

    python3 perf/rfd4/grade/cand_read.py [--json state/rfn/grade2/repeat-b4.json]

`submit_ab.sh cnd cndb <candidate tree> "--batch 4"` with `PARTS=b` and
`BLEV=-trimul_t1b8_near-pair_recycle` runs the pair on one chip at seeds 1110-1113: `cnd-b` is the
candidate's own default set (both levers on), `cndb-b` is the same tree with them signed off. The
16 designs of each are compared with the majority digests already in the json: the lever-on arm
against `both`, the lever-off arm against `off`. Equal on both sides means the flip is the graded
code and nothing else moved; a difference on the lever-off side means the candidate changed
something besides the two names, which is not a lever question.

`--on mn --off mnb --sha 7b20a865da --key main_record` reads the same pair on main after the flip (the cell of record).
Writes the json's `candidate` key and prints one line. Exit 3 on any difference, 4 if an arm has
not finished.
"""
import argparse
import json
import pathlib
import subprocess
import sys

from repeat_read import BOX, SEEDS, majority

REMOTE = r'''
cd ~/spd/rfn-grade2/out
for d in {on}-b {off}-b; do [ -f $d/done ] && {{ echo "@ $d $(cat $d/chip)"; cat $d/runs.jsonl; }}; done; true
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="/home/moritz/.coworker/state/rfn/grade2/repeat-b4.json")
    ap.add_argument("--sha", default="8a65d2c452")
    ap.add_argument("--on", default="cnd", help="lever-on arm (tree defaults)")
    ap.add_argument("--off", default="cndb", help="lever-off arm (both levers signed off)")
    ap.add_argument("--key", default="candidate", help="json key the read is written under")
    a = ap.parse_args()
    path = pathlib.Path(a.json)
    doc = json.loads(path.read_text())
    want = {"on": majority(doc["both"]["runs"]), "off": majority(doc["off"]["runs"])}

    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=40", BOX, REMOTE.format(on=a.on, off=a.off)],
                         capture_output=True, text=True, timeout=120, check=True).stdout
    arms, cur = {}, None
    for ln in out.splitlines():
        if ln.startswith("@ "):
            _, d, chip = ln.split()
            cur = arms.setdefault(d, {"arm": d, "levers": "off" if d == f"{a.off}-b" else "on",
                                      "chip": chip, "digests": {}})
        elif ln.startswith("{") and cur is not None:
            r = json.loads(ln)
            if r.get("kind") == "warm" and r.get("phase") == "measure":
                cur["digests"][str(r["seed"])] = r["design_digests"]
                cur["s_per_design"] = r.get("s_per_design")
                cur["aiclk_mhz_median"] = r.get("aiclk_mhz", {}).get("median") if isinstance(
                    r.get("aiclk_mhz"), dict) else r.get("aiclk_mhz")
                cur["host_load_per_core"] = r.get("host_load_per_core")
                cur["discard"] = r.get("discard")

    for r in arms.values():
        r["differs"] = [f"{s}:{k}" for s in SEEDS for k, (x, y) in
                        enumerate(zip(r["digests"].get(s, [None] * 4), want[r["levers"]][s])) if x != y]
        r["seeds_read"] = sorted(r["digests"])
    doc[a.key] = {"asked": "the tree's own defaults at 336 b4, seeds 1110-1113, against the majority "
                       "digests of the graded tree",
                        "tree": a.sha, "arms": list(arms.values())}
    path.write_text(json.dumps(doc, indent=1))

    if len(arms) < 2 or any(len(r["seeds_read"]) < len(SEEDS) for r in arms.values()):
        print(f"{a.key} {a.sha}: {len(arms)} of 2 arms done, "
              f"{ {d: len(r['seeds_read']) for d, r in arms.items()} } of 4 seeds")
        sys.exit(4)
    bad = {d: r["differs"] for d, r in arms.items() if r["differs"]}
    print(f"{a.key} {a.sha}: " + ("; ".join(f"{d} DIFFERS at {v}" for d, v in bad.items()) if bad
                                    else "both arms equal to the graded digests, 16 designs each"))
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
