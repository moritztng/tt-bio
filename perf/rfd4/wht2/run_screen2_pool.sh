#!/bin/bash
# rfn-wh-t2: single-chip .108 diagnostic screen v2 (bfp8 z, build spy, T2_ABL, fixed AICLK parser).
set -eu
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t2
T=${TREE:?TREE required}
CHIP=${CHIP:?CHIP required}
OUT=$R/out/screen2
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP
export PYTHONPATH="$T${PYTHONPATH:+:$PYTHONPATH}"

# Under TT_VISIBLE_DEVICES=<chip>, tt-smi -s reports 1 visible device at index 0.
python3 - "$CHIP" "$OUT/aiclk.tsv" <<'PY' &
import json, subprocess, sys, time
chip = sys.argv[1]
out = sys.argv[2]
with open(out, "w", buffering=1) as f:
    f.write("ts\taiclk_mhz\tpower_w\n")
    while True:
        try:
            s = subprocess.check_output(["tt-smi", "-s"], text=True, timeout=10)
            info = json.loads(s).get("device_info", [])
            dev = info[0] if len(info) == 1 else (info[int(chip)] if int(chip) < len(info) else None)
            tel = (dev or {}).get("telemetry", {})
            f.write(f"{time.time():.3f}\t{tel.get('aiclk')}\t{tel.get('power')}\n")
        except Exception as e:
            f.write(f"{time.time():.3f}\tERR:{e}\t\n")
        time.sleep(5)
PY
CLK_PID=$!
trap 'kill $CLK_PID 2>/dev/null || true; wait $CLK_PID 2>/dev/null || true' EXIT

rm -f "$OUT/screen.jsonl" "$OUT/ALL_DONE"
timeout 720 python "$T/perf/rfd4/wht2/t2pk_screen_v2.py" --n 352 --b 4 --reps 12 --rounds 3 --out "$OUT/screen.jsonl"
touch "$OUT/ALL_DONE"
