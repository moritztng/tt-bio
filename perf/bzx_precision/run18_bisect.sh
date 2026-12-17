#!/usr/bin/env bash
# run18: the bisect the union FAIL ordered. run17 graded main's normal set (u_m) against main's set + the
# token-DiT three (u_all) and FAILed on TM by 0.0001 at the CI edge. This arm takes the other side of the
# swap: the token-DiT three IN, triatt_lofi OUT, which is the half worth more seconds (-0.243 s of 200-step
# replay vs -0.078 s).
#   u_b = merged tree default minus triatt_lofi
# Base folds are run17/u_m, already on disk, so each chunk runs on the SAME card its u_m partner ran on
# (k0..k5 -> 0 1 2 3 0 1) and no pair is a cross-card comparison.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run18
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
LEASES=/home/ttuser/.coworker/state/leases
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$RUN"

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")
CARDS=(0 1 2 3 0 1)

card_free() { # card -> 0 if nobody holds it
  local c="$1" f="$LEASES/tt-quietbox2-card$1.json"
  fuser -s "/dev/tenstorrent/$c" 2>/dev/null && return 1
  [ -s "$f" ] || return 0
  python3 - "$f" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1]))
busy = d.get("released") is None and os.path.exists("/proc/%d" % d["pid"])
sys.exit(1 if busy else 0)
PY
}

wait_card() { # card max_minutes
  local c="$1" m="$2" i=0
  while ! card_free "$c"; do
    i=$((i+1)); [ $i -gt $((m*2)) ] && { echo "$(date -u +%FT%TZ) card$c still busy after ${m}m, giving up"; return 1; }
    [ $((i%10)) -eq 1 ] && echo "$(date -u +%FT%TZ) waiting for card$c"
    sleep 30
  done
  return 0
}

fold_arm() { # chunk_idx card inputs
  local i="$1" card="$2" inputs="$3" out rc
  out="$RUN/u_b/k$i"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip u_b/k$i (done)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start u_b/k$i [$inputs] card=$card"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 5400 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $card --arm "u_b:L=-triatt_lofi" --inputs "$inputs" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end u_b/k$i card=$card rc=$rc"
  [ $rc -eq 0 ] && { date -u +%FT%TZ > "$out/done"; return 0; }
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $card >/dev/null 2>&1
  return 1
}

chunk() { # chunk_idx
  local i="$1" c="${CARDS[$i]}"
  wait_card "$c" 120 || return 1
  fold_arm "$i" "$c" "${CHUNKS[$i]}" || fold_arm "$i" "$c" "${CHUNKS[$i]}"
}


# A timed A/B under benchlock owns the box: co-tenant folds are 1-10 % noise on a 1-4 % effect. Give a live
# benchlock holder 45 minutes to finish before folding, then go anyway so the merge is not blocked all day.
wait_benchlock() {
  local f=/home/ttuser/.coworker/state/benchlock i=0 pid
  while [ -s "$f" ]; do
    pid=$(sed -n "s/.*pid=\\([0-9]*\\).*/\\1/p" "$f" | head -1)
    [ -n "$pid" ] && [ -d "/proc/$pid" ] || return 0
    i=$((i+1)); [ $i -gt 90 ] && { echo "$(date -u +%FT%TZ) benchlock still held by pid $pid after 45m, folding anyway"; return 0; }
    [ $((i%10)) -eq 1 ] && echo "$(date -u +%FT%TZ) benchlock held by pid $pid, waiting"
    sleep 30
  done
  return 0
}

wait_benchlock

( chunk 0; chunk 4 ) & A=$!
( chunk 1; chunk 5 ) & B=$!
( chunk 2 ) & C=$!
( chunk 3 ) & D=$!
wait $A $B $C $D
echo "$(date -u +%FT%TZ) phase1 done"

missing=0
for i in 0 1 2 3 4 5; do
  [ -s "$RUN/u_b/k$i/done" ] || { echo "MISSING u_b/k$i"; missing=1; }
done
if [ $missing -eq 0 ]; then
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base u_m --test u_b --mode normal --data /home/ttuser/spd-data "$P/run17" "$RUN" \
    > "$P/grade_bisect.md" 2> "$P/grade_bisect.log"
  echo "$(date -u +%FT%TZ) grade bisect rc=$?"
fi
date -u +%FT%TZ > "$P/run18.done"
echo "$(date -u +%FT%TZ) run18 ALL DONE"
