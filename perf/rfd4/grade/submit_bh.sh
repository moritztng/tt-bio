#!/bin/bash
# Blackhole twin of submit_ab.sh, run ON the QuietBox, detached: a lever arm and its base (same tree, lever off) on
# one booked chip, each arm its own process (a trace holds the arm it was captured with). Part a runs lever then
# base on seed base 1000, part b base then lever on 1100, so the order is counterbalanced and each arm ends with
# the 32 designs the RFD4 gate used. Out dirs are <arm>-a and <arm>-b, the layout grade_wh.py reads; fair/run.py
# samples AICLK and foreign load during every batch into runs.jsonl.
#
#   submit_bh.sh <lever arm> <base arm> <tree> <chip> <out> <TT_BIO_LEVERS value> [SIZE] [SECONDS]
#
# BATCH and LANE (default 4 and 1) set --batch / --lane-width, a leg is 16 designs whatever the batch.
# BLANE is the base arm's --lane-width (default LANE), for grading a width against a width.
# BLEV is the base arm's TT_BIO_LEVERS (default none): a default flip is graded as the tree's own defaults
# (lever value "") against the same tree with the flipped lever signed off (BLEV=-<lever>).
#
# Arms run so far:
#   bpr / bprb  t414e47d8ce chip 1 +pair_recycle 512   (rfn-wh-rest's third arm: the bfp8 pair stream on Blackhole)
#   fus / fusb  t8f9b330b5c chip 1 +pair_bias_fuse 512 (D-rfn-119: the fused pair bias at the Blackhole set's HiFi2, main 7b20a865da + 95a510921b)
#   bw / bwb    tb45c84b16e chip 0 "" 352, LANE=4 BLANE=2 (D-rfn-124: the auto_width rule's width 4 against main's 2)
#   prd / prdb  t253a548132 chip 0 "" 256, BATCH=8 LANE=4 BLEV=-pair_recycle (D-rfn-121: rfn-land's flip candidate vs main's default set)
#   pbf / pbfb  t5c94d7ce96 chip 0 "" 256, BATCH=8 LANE=4 BLEV=-pair_bias_fuse (D-rfn-133: pair_bias_fuse flip candidate vs main e012a44058)
#   hoc / hocb  tc5eaa8de88 chip 3 "" 128, BATCH=32 LANE=32 BATCHES=1 LEXTRA=--heads-on-card (rfn-bh-heads: heads_on_card at 128 b32)
set -u
larm=$1 barm=$2 TREE=$(realpath "$3") N=$4 OUT=$(realpath -m "$5") lev=$6 SIZE=${7:-512} SECS=${8:-2700}
BATCH=${BATCH:-4} LANE=${LANE:-1} BLANE=${BLANE:-${LANE:-1}} BLEV=${BLEV:-}
BATCHES=${BATCHES:-$(( 16 / BATCH > 0 ? 16 / BATCH : 1 ))}
LEXTRA=${LEXTRA:-} BEXTRA=${BEXTRA:-}
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; SPEC=${SPEC:-$HOME/rfn-census/inputs/pdl1-$SIZE.yaml}
BOOK="python3 $HOME/spd/feed/book.py"; OWN=${OWN:-rfn-grade2}  # book.py keeps one booking an owner: a second chain needs its own OWN
NOTE="rfn-grade2 RFD4 $SIZE b$BATCH lane $LANE quality grade, $lev on/off, 16 designs a leg, timing, one chip"
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/TREE_SHA") chip $N"
DEADLINE=$(( $(date +%s) + ${WAIT_S:-43200} ))
while :; do   # re-adding pulls the window earlier when the work ahead ends early
  read -r S E < <($BOOK add $OWN "$N" "$SECS" --note "$NOTE")
  now=$(date +%s); [ "$S" -le "$now" ] && break
  [ "$now" -gt "$DEADLINE" ] && { stamp "no window by the deadline"; $BOOK rm $OWN; exit 4; }
  sleep $(( S - now < 60 ? S - now : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 600 9 || { stamp "lock timeout"; $BOOK rm $OWN; exit 3; }
stamp "window open, ends $(date -u -d @"$E" +%TZ)"
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:$OWN
one() {  # one <L|B> <part> <seed base>
  local arm l w ex; if [ "$1" = L ]; then arm=$larm l=$lev w=$LANE ex=$LEXTRA; else arm=$barm l=$BLEV w=$BLANE ex=$BEXTRA; fi
  local O=$OUT/$arm-$2
  [ -f "$O/done" ] && return 0
  [ $(( E - $(date +%s) )) -lt 300 ] && { stamp "window short, skip $arm-$2"; return 1; }
  rm -rf "$O"
  # shellcheck disable=SC2086
  TT_BIO_LEVERS=$l PYTHONPATH=$TREE timeout 900 "$PY" "$TREE/perf/rfd4/fair/run.py" --spec "$SPEC" --weights "$W" \
    --out "$O" --part bh-grade --shared-box --max-foreign-cores 60 --batch $BATCH --lane-width $w \
    --batches $BATCHES --max-attempts 4 --seed "$3" $ex > "$O.log" 2>&1
  local rc=$?; stamp "$arm-$2 rc=$rc"
  [ $rc = 0 ] && { echo "$N" > "$O/chip"; touch "$O/done"; }
  return $rc
}
one L a 1000; one B a 1000; one B b 1100; one L b 1100
$BOOK rm $OWN
stamp ALLDONE
