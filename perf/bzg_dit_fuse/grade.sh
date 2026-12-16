#!/bin/bash
# 44-fold normal release grade of the DiT program-count stack, fanned over this row's chips, then scored.
# The stack moves the CIF (it is a precision stack, not a placement lever), so this is what decides it.
#
#   CHIPS="16 17 18 19" RUN=/home/ttuser/bzg/bzg-dit-fuse/run1 nohup bash perf/bzg_dit_fuse/grade.sh > ... &
#
# Arms: n0 = today's served Blackhole normal set; f2 = that plus the four fusion levers. 11 ground-truth
# complexes at full size x seeds 101-104, l512 as the no-truth control, exactly perf/bzg_precision/grade_glx.sh's
# protocol (which this calls); scoring is perf/spd/grade.py, the same reader every other BZG grade used.
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dit-fuse}
RUN=${RUN:-$ROW/run1}
CHIPS=${CHIPS:-16 17 18 19}
ARM_F2=${ARM_F2:-f2:L=+dit_gres+dit_shard+dit_fc123g+atom_mod}
GPY=${GPY:-/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python}
cd "$ROW/tt-bio" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

mkdir -p "$RUN"
ROW=$ROW TREE=$ROW/tt-bio DATA=$ROW/spd-data RUN=$RUN CHIPS="$CHIPS" ARMS="n0 $ARM_F2" \
  bash perf/bzg_precision/grade_glx.sh >> "$RUN/grade_glx.log" 2>&1
log "fan-out rc=$? (arms n0 / ${ARM_F2%%:*})"
[ -s "$RUN/STOPPED" ] && { log "STOPPED: $(cat "$RUN/STOPPED")"; exit 3; }
"$GPY" perf/spd/grade.py "$RUN" --base n0 --test "${ARM_F2%%:*}" --mode normal --data "$ROW/spd-data" \
  --out "$ROW/grade_f2.md" >> "$ROW/grade_f2.log" 2>&1
log "grade rc=$? -> $ROW/grade_f2.md"
tail -5 "$ROW/grade_f2.md" 2>/dev/null
