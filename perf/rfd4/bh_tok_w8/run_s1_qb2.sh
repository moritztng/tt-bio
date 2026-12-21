#!/usr/bin/env bash
set -euo pipefail
# Stage-1 detached BH micro-screen for rfn-bh-tok-w8 on qb2:2 (waits for booking window + flock).
TAG="${1:-rfn-bh-tok-w8-s1}"
CARD="${2:-2}"
TREE="/home/ttuser/scratch/rfn-bh-tok-w8/tree"
OUT="/home/ttuser/scratch/rfn-bh-tok-w8/out"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
LOCK="$HOME/spd_qb2_chip${CARD}.lock"
mkdir -p "$OUT"
echo "[$(date -u +%FT%TZ)] waiting for booking window tag=$TAG card=$CARD"
while true; do
  read -r NOW ST EN < <(python3 -c "
import json, time
now = int(time.time())
for line in open('/home/ttuser/spd/feed/windows.tsv'):
    parts = line.strip().split('\t')
    if len(parts) >= 4 and parts[2] == '$TAG':
        print(now, int(parts[0]), int(parts[1]))
        break
else:
    print(now, 0, 0)
" 2>/dev/null || echo "$(date +%s) 0 0")
  if [ "$ST" -eq 0 ]; then
    echo "[$(date -u +%FT%TZ)] booking $TAG not found in windows.tsv, exiting"
    exit 2
  fi
  if [ "$NOW" -ge "$EN" ]; then
    echo "[$(date -u +%FT%TZ)] booking $TAG expired ($NOW >= $EN), exiting"
    exit 3
  fi
  if [ "$NOW" -ge "$ST" ]; then
    break
  fi
  sleep 10
done
echo "[$(date -u +%FT%TZ)] inside window; acquiring $LOCK"
exec 9>"$LOCK"
flock -w 300 9 || { echo "[$(date -u +%FT%TZ)] flock timeout"; exit 4; }
echo "[$(date -u +%FT%TZ)] lock acquired; running 128b128 + 256b32 micro-screen on card $CARD"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_RFD4_MM_GATE=1
cd "$TREE"
: > "$OUT/screen_128b128.jsonl"
: > "$OUT/screen_256b32.jsonl"
timeout 720 "$PY" perf/rfd4/bh_tok_w8/screen_tok_w8.py \
  --m 16384 --reps 10 --rounds 3 --out "$OUT/screen_128b128.jsonl"
echo "[$(date -u +%FT%TZ)] 128b128 done; starting 256b32"
timeout 420 "$PY" perf/rfd4/bh_tok_w8/screen_tok_w8.py \
  --m 8192 --reps 10 --rounds 3 --sites mm_gate,mm_gres_tr,mm_gres_attn,qkvg --out "$OUT/screen_256b32.jsonl"
echo "[$(date -u +%FT%TZ)] ALL DONE"
