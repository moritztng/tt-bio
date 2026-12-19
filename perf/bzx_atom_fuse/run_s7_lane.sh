#!/usr/bin/env bash
# One lane of the S7 44-fold grade. Same chunk set and claims as run_s7.sh, plus a booking guard:
# the lane stops claiming new chunks once a foreign booking on its card is less than GUARD_S away.
# Usage: run_s7_lane.sh <card> [fwd|rev] ; BOOKOWNER=<book.py owner for this card> (default fleet-bzx-atom-fuse)
set -u
WT=/home/ttuser/.coworker/wt/bzx-atom-fuse
P=$WT/perf/bzx_atom_fuse
RUN=$P/run_s7
PY=/home/ttuser/tt-bio-dev/env/bin/python
BOOK=/home/ttuser/spd/feed/book.py
CARD="${1:-0}"
ORDER="${2:-fwd}"
BOOKOWNER="${BOOKOWNER:-fleet-bzx-atom-fuse}"
GUARD_S="${GUARD_S:-2700}"
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")
declare -A SPEC=( [n0]="n0" [af]="af:L=+opm_fused+atom_dit_fuse" )
mkdir -p "$RUN"

chunk_done() { [ -s "$RUN/n0/k$1/done" ] && [ -s "$RUN/af/k$1/done" ]; }

room() { # rc 0 while this card is ours for at least GUARD_S more
  local nxt now
  nxt=$(timeout 60 python3 "$BOOK" next "$CARD" --except "$BOOKOWNER" 2>/dev/null | tr -dc 0-9)
  now=$(date +%s)
  [ -z "$nxt" ] && return 0
  [ "$nxt" -gt $((now + GUARD_S)) ]
}

claim() { local i="$1" c="$RUN/claim.k$1" pid
  chunk_done "$i" && return 1
  if [ -f "$c" ]; then pid=$(cut -d' ' -f1 "$c" 2>/dev/null)
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && return 1; fi
  echo "$$ card=$CARD $(date -u +%FT%TZ)" > "$c"; return 0
}

run_chunk() { local arm="$1" i="$2" out rc
  out="$RUN/$arm/k$i"
  [ -s "$out/done" ] && { echo "$(date -u +%FT%TZ) skip $arm/k$i (done)"; return 0; }
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $arm/k$i [${CHUNKS[$i]}] card=$CARD"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-atom-fuse \
    timeout 7200 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $CARD --arm "${SPEC[$arm]}" --inputs "${CHUNKS[$i]}" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end $arm/k$i card=$CARD rc=$rc"
  [ $rc -eq 0 ] && { date -u +%FT%TZ > "$out/done"; return 0; }
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $CARD >/dev/null 2>&1
  return 1
}

IDX=(0 1 2 3 4 5); [ "$ORDER" = rev ] && IDX=(5 4 3 2 1 0)
for pass in 1 2; do
  for i in "${IDX[@]}"; do
    room || { echo "$(date -u +%FT%TZ) card $CARD booked away within ${GUARD_S}s, lane stops"; break 2; }
    claim "$i" || continue
    run_chunk n0 "$i" && run_chunk af "$i"
    rm -f "$RUN/claim.k$i"
  done
done

for i in 0 1 2 3 4 5; do chunk_done "$i" || { echo "$(date -u +%FT%TZ) incomplete (k$i), card $CARD lane out"; exit 1; }; done
if ! (set -o noclobber; echo "$$" > "$RUN/claim.final") 2>/dev/null; then
  echo "$(date -u +%FT%TZ) another lane is finalizing"; exit 0; fi
"$PY" perf/spd/grade.py --base n0 --test af --mode normal --data /home/ttuser/spd-data "$RUN" \
  > "$P/grade_s7.md" 2> "$P/grade_s7.log"
echo "$(date -u +%FT%TZ) grade.py rc=$?"
"$PY" "$WT/perf/bzx_precision/aa_rmsd.py" "$RUN" n0 af > "$P/grade_s7_aa.txt" 2>&1 || true
python3 "$WT/perf/bzx_precision/walls.py" "$RUN" n0,af > "$P/grade_s7_walls.txt" 2>&1 || true
date -u +%FT%TZ > "$P/run_s7.done"
echo "$(date -u +%FT%TZ) run_s7 ALL DONE"
