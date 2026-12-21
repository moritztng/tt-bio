#!/bin/bash
# Pool-run wrapper for rfn-wh-t2-post-lut2 Stage 1c screen3 (WH 352 b4 bfp8 t2pk).
set -uo pipefail
TREE=${TREE:?TREE required}
CHIP=${CHIP:?CHIP required}
ROW=rfn-wh-t2-post-lut2
OUT=$HOME/rfn/$ROW/out/screen3
mkdir -p "$OUT"
rm -f "$OUT/ALL_DONE"
LOG=$OUT/screen.log
JSONL=$OUT/screen.jsonl
: > "$JSONL"
echo "$CHIP" > "$OUT/chip"
echo "$(date -u +%FT%TZ) START screen3 chip=$CHIP tree=$TREE" | tee -a "$LOG"
bash "$HOME/rfn/rfn-wh-t2/run_cell.sh" "$CHIP" "$OUT/cell" 1200 -- \
  env TT_BIO_CACHE="$HOME/japanfold/cache" \
  BOLTZ_CACHE="$HOME/japanfold/cache" \
  HF_HOME="$HOME/japanfold/cache/huggingface" \
  PYTHONPATH="$TREE:$TREE/perf" \
  python "$TREE/perf/rfd4/wh_t2_post_lut2/screen3_wh_t2.py" \
  --n 352 --b 4 --reps 15 --rounds 3 --out "$JSONL"
rc=$?
echo "$(date -u +%FT%TZ) END screen3 rc=$rc" | tee -a "$LOG"
[ "$rc" -eq 0 ] && touch "$OUT/ALL_DONE"
exit "$rc"
