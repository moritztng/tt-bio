#!/usr/bin/env bash
# run17: grade the rebased union against main's own normal set.
#   u_m   = merged tree minus dit_hifi2, dit_mask8, dit_w8  == origin/main's BH_LEVERS_NORMAL
#   u_all = merged tree default                             == main's set + the token-DiT bfp8 three
# Both arms of a chunk run back to back on the SAME card, so a pair is never a cross-card comparison.
# A smoke fold gates the run: the merge put dit_w8's bfloat8_b weights under main's new dit_ew_f32 swiglu3
# path for the first time, so a systematic crash should cost one fold, not twelve chunks.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run17
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$RUN"

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")
CARDS=(0 1 2 3 0 1)

fold_arm() { # arm spec chunk_idx card inputs
  local arm="$1" spec="$2" i="$3" card="$4" inputs="$5" out rc
  out="$RUN/$arm/k$i"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip $arm/k$i (done)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $arm/k$i [$inputs] card=$card"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 5400 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $card --arm "$spec" --inputs "$inputs" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end $arm/k$i card=$card rc=$rc"
  [ $rc -eq 0 ] && { date -u +%FT%TZ > "$out/done"; return 0; }
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $card >/dev/null 2>&1
  return 1
}

# smoke: one cold fold of the union default on card 0
if [ ! -s "$RUN/smoke/done" ]; then
  rm -rf "$RUN/smoke"; mkdir -p "$RUN/smoke"
  echo "$(date -u +%FT%TZ) smoke start"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 2400 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$RUN/smoke" \
      --chip 0 --arm "u_all:L=" --inputs 28VJ --seed 101 --warm 0
  src=$?
  echo "$(date -u +%FT%TZ) smoke rc=$src"
  if [ $src -ne 0 ]; then echo "$(date -u +%FT%TZ) SMOKE FAILED, run17 aborted"; date -u +%FT%TZ > "$P/run17.failed"; exit 1; fi
  date -u +%FT%TZ > "$RUN/smoke/done"
fi

pair() { # chunk_idx card
  local i="$1" card="$2"
  fold_arm u_m   "u_m:L=-dit_hifi2,-dit_mask8,-dit_w8" "$i" "$card" "${CHUNKS[$i]}" || \
    fold_arm u_m "u_m:L=-dit_hifi2,-dit_mask8,-dit_w8" "$i" "$card" "${CHUNKS[$i]}"
  fold_arm u_all "u_all:L=" "$i" "$card" "${CHUNKS[$i]}" || \
    fold_arm u_all "u_all:L=" "$i" "$card" "${CHUNKS[$i]}"
}

( pair 0 0; pair 4 0 ) & A=$!
( pair 1 1; pair 5 1 ) & B=$!
( pair 2 2 ) & C=$!
( pair 3 3 ) & D=$!
wait $A $B $C $D
echo "$(date -u +%FT%TZ) phase1 done"

# sweep anything missing onto card 0, one at a time
for i in 0 1 2 3 4 5; do
  [ -s "$RUN/u_m/k$i/done" ] && [ -s "$RUN/u_all/k$i/done" ] && continue
  pair $i 0
done

missing=0
for i in 0 1 2 3 4 5; do
  for arm in u_m u_all; do
    [ -s "$RUN/$arm/k$i/done" ] || { echo "MISSING $arm/k$i"; missing=1; }
  done
done
if [ $missing -eq 0 ]; then
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base u_m --test u_all --mode normal --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_union.md" 2> "$P/grade_union.log"
  echo "$(date -u +%FT%TZ) grade union rc=$?"
fi
date -u +%FT%TZ > "$P/run17.done"
echo "$(date -u +%FT%TZ) run17 ALL DONE"
