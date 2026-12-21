#!/usr/bin/env python3
"""Submit paired S11 + S512 Wormhole accuracy grades (44 paired folds/set) to ~/spd/pool/queue/ on .110."""
import argparse
from pathlib import Path

S11 = ["28VJ", "9DBP", "9HL2", "9LLG", "9LV4", "9PCQ", "9TH6", "9TY2", "9W3L", "9W89", "9W8A"]
S512 = [f"{p}_512" for p in S11]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--model", required=True, choices=("mol1", "opendde-v2"))
    ap.add_argument("--base-arm", required=True, help="e.g. base:L=...:fast:trace or base:L=...:trace")
    ap.add_argument("--test-arm", required=True, help="e.g. test:L=...:fast:trace or test:L=...:trace")
    ap.add_argument("--sets", default="s11,s512")
    ap.add_argument("--chunks", type=int, default=4, help="Number of pool jobs per (set, arm)")
    ap.add_argument("--prio", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    q = Path("/home/ubuntu/spd/pool/queue")
    run_cell = "/home/ubuntu/whx/whx-mol1-ddev2/run_cell.sh"
    runs = f"/home/ubuntu/whx/whx-mol1-ddev2/runs/{a.tag}"

    for sname in a.sets.split(","):
        slist = S11 if sname == "s11" else S512
        for arm_label, arm_spec in (("base", a.base_arm), ("test", a.test_arm)):
            for ci in range(a.chunks):
                sub = slist[ci::a.chunks]
                if not sub:
                    continue
                jname = f"{a.tag}-{sname}-{arm_label}-c{ci}"
                inps = ",".join(sub)
                # 3 warm + 1 cold = 4 seeds (101, 102, 103, 104)
                script = f"""# whx-mol1-ddev2 {jname}
# mem: 24
# cap: 2400
set -u
O={runs}/{sname}/{arm_label}_c{ci}
rm -rf "$O"; mkdir -p "$O"
TREE={a.tree} SHARE=32 bash {run_cell} $CHIP "$O" 2100 -- python perf/spd/bench.py --out "$O" --chip $CHIP --model {a.model} --arm "{arm_spec}" --inputs {inps} --seed 101 --warm 3 --data /home/ubuntu/spd-data
rc=$?
echo "DONE rc=$rc" > "$O/done"
exit $rc
"""
                p = q / f"{a.prio}-whx-mol1-ddev2-{jname}.sh"
                if a.dry_run:
                    print(f"[DRY] {p.name}: inputs={inps}")
                else:
                    p.write_text(script)
                    p.chmod(0o755)
                    print(f"queued {p.name}: inputs={inps}")

if __name__ == "__main__":
    main()
