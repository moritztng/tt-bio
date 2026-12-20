#!/bin/bash
# rfn-wh-t2: single-chip .108 screen for t2_ln_nogb, t2_lofi, and t2_retile_batch on trimul_t2pk (352 b4 bfp8).
# Records in-run AICLK samples via tt-smi -s and runs perf/rfd4/wht2/t2pk_screen.py.
set -eu
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t2
T=${TREE:?TREE required}
CHIP=${CHIP:?CHIP required}
OUT=$R/out/screen
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP
export PYTHONPATH="$T${PYTHONPATH:+:$PYTHONPATH}"

# Sample AICLK during the screen so every timing carries a clock measurement.
python3 - "$CHIP" "$OUT/aiclk.tsv" <<'PY' &
import json, subprocess, sys, time
chip = sys.argv[1]
out = sys.argv[2]
with open(out, "w", buffering=1) as f:
    f.write("ts\taiclk_mhz\n")
    while True:
        try:
            s = subprocess.check_output(["tt-smi", "-s"], text=True, timeout=10)
            d = json.loads(s)
            info = d.get("device_info", [])
            clk = None
            for i, dev in enumerate(info):
                if str(i) == str(chip):
                    clk = dev.get("telemetry", {}).get("aiclk")
                    break
            f.write(f"{time.time():.3f}\t{clk}\n")
        except Exception as e:
            f.write(f"{time.time():.3f}\tERR:{e}\n")
        time.sleep(5)
PY
CLK_PID=$!
trap 'kill $CLK_PID 2>/dev/null || true; wait $CLK_PID 2>/dev/null || true' EXIT

rm -f "$OUT/screen.jsonl" "$OUT/ALL_DONE"
timeout 600 python "$T/perf/rfd4/wht2/t2pk_screen.py" --n 352 --b 4 --reps 12 --rounds 4 --out "$OUT/screen.jsonl"
touch "$OUT/ALL_DONE"
