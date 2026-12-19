#!/usr/bin/env bash
# S7 grade: `opm_fused` + `atom_dit_fuse` (ONE stack) vs main's shipped Boltz-2 BH normal, 44-fold protocol.
# 11 ground-truth complexes x seeds 101-104 + the l512 no-truth control, 5 samples, traced default path.
# Chunked two inputs at a time; one card grades BOTH arms of a chunk, so no arm pair straddles two cards.
# Usage: run_s7.sh <card> [fwd|rev]   -- a second lane on another free card is safe (per-chunk claims).
set -u
WT=/home/ttuser/.coworker/wt/bzx-atom-fuse
P=$WT/perf/bzx_atom_fuse
RUN=$P/run_s7
PY=/home/ttuser/tt-bio-dev/env/bin/python
CARD="${1:-0}"
ORDER="${2:-fwd}"
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")
declare -A SPEC=( [n0]="n0" [af]="af:L=+opm_fused+atom_dit_fuse" )
mkdir -p "$RUN"

chunk_done() { [ -s "$RUN/n0/k$1/done" ] && [ -s "$RUN/af/k$1/done" ]; }

claim() { # i -- rc 0 if this lane owns chunk i
  local i="$1" c="$RUN/claim.k$1" pid
  chunk_done "$i" && return 1
  if [ -f "$c" ]; then
    pid=$(cut -d' ' -f1 "$c" 2>/dev/null)
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && return 1
  fi
  echo "$$ card=$CARD $(date -u +%FT%TZ)" > "$c"
  return 0
}

run_chunk() { # arm i
  local arm="$1" i="$2" out rc
  out="$RUN/$arm/k$i"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip $arm/k$i (done)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $arm/k$i [${CHUNKS[$i]}] card=$CARD"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-atom-fuse \
    timeout 7200 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $CARD --arm "${SPEC[$arm]}" --inputs "${CHUNKS[$i]}" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end $arm/k$i card=$CARD rc=$rc"
  if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$out/done"; return 0; fi
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $CARD >/dev/null 2>&1
  return 1
}

IDX=(0 1 2 3 4 5)
[ "$ORDER" = rev ] && IDX=(5 4 3 2 1 0)

for pass in 1 2; do
  for i in "${IDX[@]}"; do
    claim "$i" || continue
    run_chunk n0 "$i" && run_chunk af "$i"
    rm -f "$RUN/claim.k$i"
  done
  echo "$(date -u +%FT%TZ) pass$pass done (card $CARD)"
done

missing=0
for i in 0 1 2 3 4 5; do chunk_done "$i" || { echo "MISSING k$i"; missing=1; }; done
if [ $missing -ne 0 ]; then
  echo "$(date -u +%FT%TZ) incomplete on card $CARD, no grade"
  exit 1
fi
# finalize once
if ! (set -o noclobber; echo "$$" > "$RUN/claim.final") 2>/dev/null; then
  echo "$(date -u +%FT%TZ) another lane is finalizing"; exit 0
fi
"$PY" perf/spd/grade.py --base n0 --test af --mode normal --data /home/ttuser/spd-data "$RUN" \
  > "$P/grade_s7.md" 2> "$P/grade_s7.log"
echo "$(date -u +%FT%TZ) grade.py rc=$?"
"$PY" "$WT/perf/bzx_precision/aa_rmsd.py" "$RUN" n0 af > "$P/grade_s7_aa.txt" 2>&1 || true
python3 "$WT/perf/bzx_precision/walls.py" "$RUN" n0,af > "$P/grade_s7_walls.txt" 2>&1 || true
date -u +%FT%TZ > "$P/run_s7.done"
echo "$(date -u +%FT%TZ) run_s7 ALL DONE"
