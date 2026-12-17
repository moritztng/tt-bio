#!/usr/bin/env bash
# run19: the last evidence this branch owes. The union FAILed the normal bar both ways (grade_union.md,
# grade_bisect.md), so the token-DiT three went back to --fast and the branch's whole delta against main is
# now fast-only: dit_w8 + dit_qkvf_h2. That delta has never been graded on THIS base (run7/f_prec graded it
# on 659e18c1f, before main took ie_dev, dit_ew_f32, dit_cond_sh8, atom_trans_gres and triatt_lofi), so grade it.
#   f_m = this tree --fast minus the two = main's BH_LEVERS_FAST, verified set-equal off device
#   f_b = this tree --fast
# Then the release gate on the same sha, both arms. Cards 1 and 3 only: card 0 is bzx-diffusion-d3's and
# card 2 is bzx-recensus's chain chip.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run19
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
LEASES=/home/ttuser/.coworker/state/leases
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$RUN"

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")
ARM_M="f_m:fast:L=-dit_w8-dit_qkvf_h2"
ARM_B="f_b:fast"

card_free() {
  c="$1"; f="$LEASES/tt-quietbox2-card$c.json"
  fuser -s "/dev/tenstorrent/$c" 2>/dev/null && return 1
  [ -s "$f" ] || return 0
  python3 - "$f" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1]))
busy = d.get("released") is None and os.path.exists("/proc/%d" % d["pid"])
sys.exit(1 if busy else 0)
PY
}

wait_card() {
  c="$1"; m="$2"; n=0
  while ! card_free "$c"; do
    n=$((n+1)); [ $n -gt $((m*2)) ] && { echo "$(date -u +%FT%TZ) card$c busy after ${m}m, giving up"; return 1; }
    [ $((n%10)) -eq 1 ] && echo "$(date -u +%FT%TZ) waiting for card$c"
    sleep 30
  done
  return 0
}

# A sibling's benchlocked timed A/B owns the box: an accuracy grade would contaminate its seconds. Wait up to
# 45 min, then fold anyway and say so in the log, so one stuck lock cannot park the merge indefinitely.
wait_benchlock() {
  f=/home/ttuser/.coworker/state/benchlock; n=0
  while [ -s "$f" ]; do
    pid=$(sed -n "s/.*pid=\([0-9]*\).*/\1/p" "$f" | head -1)
    [ -n "$pid" ] && [ -d "/proc/$pid" ] || return 0
    n=$((n+1)); [ $n -gt 90 ] && { echo "$(date -u +%FT%TZ) benchlock still held by pid $pid after 45m, folding anyway"; return 0; }
    [ $((n%10)) -eq 1 ] && echo "$(date -u +%FT%TZ) benchlock held by pid $pid, waiting"
    sleep 30
  done
  return 0
}

fold_arm() {
  k="$1"; card="$2"; name="$3"; spec="$4"
  out="$RUN/$name/k$k"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip $name/k$k (done)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $name/k$k [${CHUNKS[$k]}] card=$card"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 5400 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $card --arm "$spec" --inputs "${CHUNKS[$k]}" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end $name/k$k card=$card rc=$rc"
  [ $rc -eq 0 ] && { date -u +%FT%TZ > "$out/done"; return 0; }
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $card >/dev/null 2>&1
  return 1
}

lane() {
  card="$1"; shift
  for job in "$@"; do
    k="${job%%:*}"; which="${job##*:}"
    if [ "$which" = m ]; then name=f_m; spec="$ARM_M"; else name=f_b; spec="$ARM_B"; fi
    wait_card "$card" 60 || { echo "$(date -u +%FT%TZ) lane card$card gave up before $name/k$k"; return 1; }
    fold_arm "$k" "$card" "$name" "$spec" || fold_arm "$k" "$card" "$name" "$spec"
  done
}

wait_benchlock

lane 1 0:m 0:b 1:m 1:b 2:m 2:b & A=$!
lane 3 3:m 3:b 4:m 4:b 5:m 5:b & B=$!
wait $A $B
echo "$(date -u +%FT%TZ) phase1 done"

# phase 2: serial retry for anything missing, on whichever of 1/3 is free.
for name in f_m f_b; do
  if [ "$name" = f_m ]; then spec="$ARM_M"; else spec="$ARM_B"; fi
  for k in 0 1 2 3 4 5; do
    [ -s "$RUN/$name/k$k/done" ] && continue
    for card in 1 3; do
      card_free "$card" || continue
      fold_arm "$k" "$card" "$name" "$spec" && break
    done
  done
done

missing=0
for name in f_m f_b; do
  for k in 0 1 2 3 4 5; do
    [ -s "$RUN/$name/k$k/done" ] || { echo "MISSING $name/k$k"; missing=1; }
  done
done
if [ $missing -eq 0 ]; then
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base f_m --test f_b --mode fast --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_fast_final.md" 2> "$P/grade_fast_final.log"
  echo "$(date -u +%FT%TZ) grade fast rc=$?"
else
  echo "$(date -u +%FT%TZ) folds missing, no grade written"
fi
date -u +%FT%TZ > "$P/run19_grade.done"

# phase 3: the release gate on the final sha, both arms, on a free card.
for card in 1 3; do
  if card_free "$card"; then
    echo "$(date -u +%FT%TZ) release gate on card$card"
    CARD=$card bash "$P/run15_gate.sh" >> "$P/run15.log" 2>&1
    break
  fi
done
date -u +%FT%TZ > "$P/run19.done"
echo "$(date -u +%FT%TZ) run19 ALL DONE (missing=$missing)"
