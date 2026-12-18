#!/bin/bash
# bzg-dit-stepprec final timing: price the chosen lever set on top of the ship stack, ABBA across chips.
#
#   setsid bash abba.sh <lever-spec>     e.g. abba.sh +dit_hifi2+dit_w8+dit_qkvf_h2
#
# Env knobs (all optional):
#   WIDTH=8|16          batch width passed to cell1.py (default 8)
#   CHIPS="18 19 ..."   chip list (default "18 19 20 21 22 23 25")
#   OUT_SUBDIR=abba-w8  output subdir under $R (default abba-w${WIDTH})
#   ARM_TAG=sp          test arm name in leg files (default sp)
#   DUR=300             steady duration per leg in seconds
#
# Both arms run the SAME frozen tree (`sweep-tree`, the graded one), so the only difference between them is
# TT_BIO_LEVERS: `<ARM_TAG>` = ship stack PLUS <lever-spec>, `n0` = ship stack as served.
# <lever-spec> MUST open with `+` or `-` (model_levers replaces the whole normal set when a spec has no
# leading sign — a bug that cost the first launch 11.95 s/fold naked folds); we normalize and preflight-check
# the parsed lever set on CPU before opening any chip.
set -u
LEV=${1:?usage: abba.sh <+lever-spec>}
case "$LEV" in +*|-*) ;; *) LEV="+$LEV" ;; esac
WIDTH=${WIDTH:-8}
CHIPS=${CHIPS:-"18 19 20 21 22 23 25"}
OUT_SUBDIR=${OUT_SUBDIR:-abba-w${WIDTH}}
ARM_TAG=${ARM_TAG:-sp}
R=/home/ttuser/bzg/bzg-dit-stepprec; T=sweep-tree
D=$R/$OUT_SUBDIR
STOP=$R/STOPPED-$OUT_SUBDIR
RUN=$R/$T/perf/bzg_cell1/run.sh
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
PY=/home/ttuser/bzg/env/bin/python
. $R/$T/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
stopped() { [ -e "$STOP" ] && echo yes; }
mkdir -p "$D" "$R/out"

# CPU preflight: confirm TT_BIO_LEVERS edits BH_LEVERS_NORMAL rather than replacing it (0 device opens).
PRE=$(cd "$R/$T" && env TT_BIO_LEVERS="$LEV" PYTHONPATH="$R/$T" $PY -c '
import tt_bio.boltz2 as b, tt_bio.tenstorrent as t
base = t.model_levers(b.BH_LEVERS_NORMAL, b.BH_LEVERS_FAST, spec="")
lv = t.model_levers(b.BH_LEVERS_NORMAL, b.BH_LEVERS_FAST)
assert base.issubset(lv) or len(lv) >= len(base) - 5, f"unexpected lever wipe: {len(lv)} vs {len(base)}"
print(f"base={len(base)} test={len(lv)} added={sorted(lv - base)} removed={sorted(base - lv)}")
') || { log "PREFLIGHT FAILED for LEV=$LEV"; exit 2; }
log "preflight ok: $PRE"

cell() {   # cell <chip> <arm> <name>: one duration-timed leg, retry once on transient eth-core bring-up
  local c=$1 arm=$2 name=$3 d=$D/c$1-$2 lv= rc=1 try
  mkdir -p "$d"; [ -d "$d/metal-cache" ] || cp -a "$SEED_CACHE" "$d/metal-cache" 2>/dev/null || mkdir -p "$d/metal-cache"
  [ "$arm" = "$ARM_TAG" ] && lv=$LEV
  for try in 1 2; do
    [ -n "$(stopped)" ] && return 3
    env TT_BIO_LEVERS="$lv" BZG_DIR="$d" DURATION_S="${DUR:-300}" TIMING_LOCK_MODE=sh \
      timeout 2700 bash "$RUN" "$name" "$c" --width "$WIDTH" >> "$R/out/${OUT_SUBDIR}.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && break
    grep -q "active ethernet core" "$d/out/${name}.log" 2>/dev/null || break
    log "cell $name c$c try $try rc=$rc (eth core), retrying once"
    rm -f "$d/out/${name}.json"
  done
  log "cell $name c$c rc=$rc"
  return $rc
}
timer() {  # timer <chip> <first arm>: two ABBA pairs
  local c=$1 p a ord=("$ARM_TAG n0" "n0 $ARM_TAG")
  [ "$2" = n0 ] && ord=("n0 $ARM_TAG" "$ARM_TAG n0")
  for p in 1 2; do
    for a in ${ord[p-1]}; do
      [ -n "$(stopped)" ] && return 3
      cell "$c" "$a" "${a}_w${WIDTH}_c${c}_p${p}"
    done
  done
}
guard() { while sleep 180; do why=$(foreign) && { log "STOP: $why"; echo "$why" > "$STOP"
  pkill -INT -f "cell1[.]py.*--work-dir $D/"; sleep 30; pkill -KILL -f "cell1[.]py.*--work-dir $D/"; return; }
  done; }

rm -f "$STOP"
why=$(foreign) && { log "refused: $why"; exit 3; }
log "abba start subdir=$OUT_SUBDIR width=$WIDTH lever=$LEV chips=($CHIPS) tree=$(md5sum $R/$T/tt_bio/tenstorrent.py | cut -c1-8)"
guard & G=$!
i=0
for c in $CHIPS; do
  i=$((i + 1)); [ $((i % 2)) = 1 ] && first=$ARM_TAG || first=n0
  timer "$c" "$first" > "$R/out/${OUT_SUBDIR}_c${c}.log" 2>&1 &
  sleep 2
done
wait $(jobs -p | grep -v "^$G$")
kill "$G" 2>/dev/null
[ -n "$(stopped)" ] && { log "STOPPED"; exit 3; }
$PY "$R/$T/perf/bzg_ship_cell/read_cells.py" "$D" "$ARM_TAG" n0 > "$D/summary.txt" 2>&1
cat "$D/summary.txt"
log "ABBA DONE ($OUT_SUBDIR)"
