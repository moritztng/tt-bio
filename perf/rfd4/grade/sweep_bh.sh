#!/bin/bash
# Blackhole twin of sweep_shapes.sh, run ON the QuietBox, detached: one booked chip, one cold batch a shape,
# the tree's own lever set (no TT_BIO_LEVERS), no base arm and no timing. It answers "does every shape the
# new default set reaches run and give whole designs".
#
#   sweep_bh.sh <tree> <chip> <out> <shape> [shape ...]
#
# A shape is `<tokens>:<width>` or `<tokens>:<width>:fast` (the CLI's --fast). Specs are derived from
# pdl1-256.yaml (binder length = tokens - 115, same target and conditions). A shape writes <out>/sw-<tokens>b<width>[f]/
# with `rc` and, on rc 0, `done`; a shape with `done` is skipped, so a rerun finishes what a short window left.
set -u
TREE=$(realpath "$1") N=$2 OUT=$(realpath -m "$3"); shift 3
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; REF=${REF:-$HOME/rfn-census/inputs/pdl1-256.yaml}
SECS=${SECS:-5400} SEED=${SEED:-1200}
BOOK="python3 $HOME/spd/feed/book.py"; OWN=${OWN:-rfn-grade2}  # book.py keeps one booking an owner: a second chain needs its own OWN
NOTE="rfn-grade2 RFD4 shape crash sweep, $# shapes, one cold batch each, no timing, one chip"
mkdir -p "$OUT/specs"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/TREE_SHA") chip $N shapes $*"
for s in "$@"; do t=${s%%:*}; b=$((t - 115))
  sed -e "s|\"141-141, |\"$b-$b, |" -e "s|^pdl1_binder_256:|pdl1_binder_$t:|" \
      -e "s|input: 5o45|input: $(dirname "$REF")/5o45|" "$REF" > "$OUT/specs/pdl1-$t.yaml"
done
DEADLINE=$(( $(date +%s) + ${WAIT_S:-43200} ))
while :; do
  read -r S E < <($BOOK add $OWN "$N" "$SECS" --note "$NOTE")
  now=$(date +%s); [ "$S" -le "$now" ] && break
  [ "$now" -gt "$DEADLINE" ] && { stamp "no window by the deadline"; $BOOK rm $OWN; exit 4; }
  sleep $(( S - now < 60 ? S - now : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 600 9 || { stamp "lock timeout"; $BOOK rm $OWN; exit 3; }
stamp "window open, ends $(date -u -d @"$E" +%TZ)"
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:$OWN
FAST="import os, runpy, sys; from tt_bio.tenstorrent import set_fast_mode; set_fast_mode(True); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name='__main__')"
for s in "$@"; do
  IFS=: read -r t w mode <<< "$s"
  O=$OUT/sw-${t}b$w; pre=(); [ "${mode:-}" = fast ] && { O=${O}f; pre=(-c "$FAST"); }
  [ -f "$O/done" ] && continue
  [ $(( E - $(date +%s) )) -lt 420 ] && { stamp "window short, stop before $s"; break; }
  rm -rf "$O"
  TT_BIO_LEVERS= PYTHONPATH=$TREE timeout 900 "$PY" "${pre[@]}" "$TREE/perf/rfd4/fair/run.py" --spec "$OUT/specs/pdl1-$t.yaml" \
    --weights "$W" --out "$O" --part bh-sweep --shared-box --max-foreign-cores 60 --batch "$w" \
    --batches 1 --max-attempts 1 --seed "$SEED" > "$O.log" 2>&1
  rc=$?; mkdir -p "$O"; echo $rc > "$O/rc"; echo "$N" > "$O/chip"; stamp "$s rc=$rc"
  [ $rc = 0 ] && touch "$O/done"
done
$BOOK rm $OWN
stamp ALLDONE $(ls -d "$OUT"/sw-*/done 2>/dev/null | wc -l) of $# done
