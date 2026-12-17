#!/usr/bin/env bash
# run18b: the bisect the union FAIL ordered, relaunched after run18 died on a bash bug
# (`local i="$1" c="${CARDS[$i]}"` expands CARDS[$i] BEFORE `local i` binds, so `set -u` killed every chunk).
#   u_b = merged tree default minus triatt_lofi = main's normal set, triatt_lofi OUT, the token-DiT three IN.
# Base folds are run17/u_m, already on disk. Card pairing is NOT needed: run17's smoke fold (28VJ, seed 101,
# arm u_all, card 0) and u_all/k3 (same input/seed/arm, card 3) carry the SAME digest 9e094a78ea3b746b, so a
# fold is bit-identical across qb2's cards. Chunks therefore take whichever card is free.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run18b
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
LEASES=/home/ttuser/.coworker/state/leases
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$RUN"

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")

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
  local c="$1" m="$2" n=0
  while ! card_free "$c"; do
    n=$((n+1)); [ $n -gt $((m*2)) ] && { echo "$(date -u +%FT%TZ) card$c still busy after ${m}m, giving up"; return 1; }
    [ $((n%10)) -eq 1 ] && echo "$(date -u +%FT%TZ) waiting for card$c"
    sleep 30
  done
  return 0
}

fold_arm() { # chunk_idx card inputs
  local k="$1" card="$2" inputs="$3" out rc
  out="$RUN/u_b/k$k"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip u_b/k$k (done)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start u_b/k$k [$inputs] card=$card"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 5400 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $card --arm "u_b:L=-triatt_lofi" --inputs "$inputs" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end u_b/k$k card=$card rc=$rc"
  [ $rc -eq 0 ] && { date -u +%FT%TZ > "$out/done"; return 0; }
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $card >/dev/null 2>&1
  return 1
}

lane() { # card chunk_idx...
  local card="$1"; shift
  local k
  for k in "$@"; do
    wait_card "$card" 60 || { echo "$(date -u +%FT%TZ) lane card$card gave up before k$k"; return 1; }
    fold_arm "$k" "$card" "${CHUNKS[$k]}" || fold_arm "$k" "$card" "${CHUNKS[$k]}"
  done
}

# A timed A/B under benchlock owns the box. Give a live holder 30 min, then fold anyway: the merge has been
# blocked on this verdict since 13:26Z and run18's bash bug already cost 45 min of waiting for nothing.
wait_benchlock() {
  local f=/home/ttuser/.coworker/state/benchlock n=0 pid
  while [ -s "$f" ]; do
    pid=$(sed -n "s/.*pid=\\([0-9]*\\).*/\\1/p" "$f" | head -1)
    [ -n "$pid" ] && [ -d "/proc/$pid" ] || return 0
    n=$((n+1)); [ $n -gt 50 ] && { echo "$(date -u +%FT%TZ) benchlock still held by pid $pid after 25m, folding anyway"; return 0; }
    [ $((n%10)) -eq 1 ] && echo "$(date -u +%FT%TZ) benchlock held by pid $pid, waiting"
    sleep 30
  done
  return 0
}

wait_benchlock

# Two lanes only. Card 0 is held by kestrel-quality and card 2 is bzx-recensus chain chip (board 13:58Z,
# pid 168873), so this run never touches either. k2 (9W3L,9LV4) would also have been kept off card 2 anyway:
# it hit an L1 circular-buffer clash there twice in run17 and folded clean on card 0.
lane 1 2 0 4 & A=$!
lane 3 3 1 5 & B=$!
wait $A $B
echo "$(date -u +%FT%TZ) phase1 done"

# phase 2: anything still missing gets a serial retry on the first free card.
for k in 0 1 2 3 4 5; do
  [ -s "$RUN/u_b/k$k/done" ] && continue
  for card in 1 3; do
    card_free "$card" || continue
    fold_arm "$k" "$card" "${CHUNKS[$k]}" && break
  done
done

missing=0
for k in 0 1 2 3 4 5; do
  [ -s "$RUN/u_b/k$k/done" ] || { echo "MISSING u_b/k$k"; missing=1; }
done
if [ $missing -eq 0 ]; then
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base u_m --test u_b --mode normal --data /home/ttuser/spd-data "$P/run17" "$RUN" \
    > "$P/grade_bisect.md" 2> "$P/grade_bisect.log"
  echo "$(date -u +%FT%TZ) grade bisect rc=$?"
fi
date -u +%FT%TZ > "$P/run18b.done"
echo "$(date -u +%FT%TZ) run18b ALL DONE"
