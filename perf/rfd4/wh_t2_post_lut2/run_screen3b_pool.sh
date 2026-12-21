#!/bin/bash
# Pool-run wrapper for rfn-wh-t2-post-lut2 Stage 1c screen3b (hang-free WH 352 b4 bfp8 t2pk).
set -uo pipefail
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t2-post-lut2
T=${TREE:?TREE required}
CHIP=${CHIP:?CHIP required}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/screen3b
mkdir -p "$OUT"
rm -f "$OUT/ALL_DONE"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
  "$CHIP" > "$OUT/chip" 2>/dev/null || echo "$CHIP ?" > "$OUT/chip"

LOG=$OUT/screen.log
JSONL=$OUT/screen.jsonl
: > "$JSONL"
echo "$(date -u +%FT%TZ) START screen3b chip=$CHIP tree=$T" | tee "$LOG"
TREE=$T bash "$R/run_cell.sh" "$CHIP" "$OUT/cell" 1200 -- \
  env TT_BIO_CACHE="$CACHE" \
  BOLTZ_CACHE="$CACHE" \
  HF_HOME="$CACHE/huggingface" \
  PYTHONPATH="$T:$T/perf" \
  python "$T/perf/rfd4/wh_t2_post_lut2/screen3b_wh_t2.py" \
  --n 352 --b 4 --reps 15 --rounds 3 --out "$JSONL"
rc=$?
echo "$(date -u +%FT%TZ) END screen3b rc=$rc" | tee -a "$LOG"
[ "$rc" -eq 0 ] && touch "$OUT/ALL_DONE"
exit "$rc"
