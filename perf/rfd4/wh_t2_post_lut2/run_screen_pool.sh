#!/bin/bash
# rfn-wh-t2-post-lut2 Stage 1: WH 352 b4 bfp8 T2PK post-LUT2 screen + full T2_ABL under run_cell.sh (AICLK 1000 MHz).
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t2-post-lut2
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/screen1
mkdir -p "$OUT"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
  "$CHIP" > "$OUT/chip" 2>/dev/null || echo "$CHIP ?" > "$OUT/chip"

rm -f "$OUT/screen.jsonl"
echo "$(date -u +%FT%TZ) START screen1 chip=$CHIP tree=$T" | tee "$OUT/screen.log"
TREE=$T bash "$R/run_cell.sh" "$CHIP" "$OUT/cell" 1200 -- \
  env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
  PYTHONPATH="$T:$T/perf" \
  python "$T/perf/rfd4/wh_t2_post_lut2/screen_wh_t2.py" --n 352 --b 4 --reps 15 --rounds 3 --out "$OUT/screen.jsonl"
rc=$?
echo "$(date -u +%FT%TZ) END screen1 rc=$rc" | tee -a "$OUT/screen.log"
[ "$rc" = 0 ] && touch "$OUT/ALL_DONE"
exit "$rc"
