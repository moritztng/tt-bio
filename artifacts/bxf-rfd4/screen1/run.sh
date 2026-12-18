#!/bin/bash
# bxf-rfd4 pass 2: the four levers RFD4 runs on Wormhole and has never been measured with on
# Blackhole, screened at the packing pass 1 won with (b4), all seven legs in ONE process so every
# arm sees one engine build, one clock and one box. Under benchlock: co-tenant noise on qb2 is
# 1-10 % and these levers move 1-6 %, so an unlocked screen would measure the box, not the lever.
#   usage: run.sh [card] [reps]
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=${1:-0}; REPS=${2:-6}
OUT=$WT/artifacts/bxf-rfd4/screen1
LOG=$OUT/run.log
WAITPID=${WAITPID:-0}
cd "$WT" || exit 1
mkdir -p "$OUT"
# Pass 1 still owns the card; do not queue for the lock while its reps are running.
if [ "$WAITPID" != 0 ]; then
  echo "=== $(date -u +%FT%TZ) waiting for pid $WAITPID (pass 1) to finish" >> "$LOG"
  for _ in $(seq 1 120); do kill -0 "$WAITPID" 2>/dev/null || break; sleep 30; done
fi
LEGS='trimul_t1b8_near;trimul_t2_psig;trimul_t1_fgmask;trimul_t1_stats;trimul_t1_stats2;trimul_t1b8_near,trimul_t2_psig,trimul_t1_fgmask,trimul_t1_stats,trimul_t1_stats2'
echo "=== $(date -u +%FT%TZ) asking for benchlock" >> "$LOG"
TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
  /home/ttuser/.coworker/scripts/benchlock.sh worker:bxf-rfd4 -- \
  timeout 10800 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/result.json" --pack b4 \
    --lever-legs "$LEGS" --reps "$REPS" --designs 4 >> "$LOG" 2>&1
echo "=== rc=$? $(date -u +%FT%TZ) finished" >> "$LOG"
