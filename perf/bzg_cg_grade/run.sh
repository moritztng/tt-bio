#!/bin/bash
# bzg-cg-grade on .33: release gate for TT_BIO_BH_CLOCK_GATING on one chip, detached.
#   1. reset, arm n0 = TT_BIO_BH_CLOCK_GATING=0 (main's runtime: dram split overlay, precompiled firmware),
#      11 truth complexes + l512, seeds 101-108 (88 graded folds)
#   2. reset, arm cg = default (gated), same 96 folds
#   3. soak: still gated, no reset, seeds 109-117 (108 more folds; 204 gated folds in all)
#   4. reset, heartbeat must climb, then score cg vs n0 with perf/spd/grade.py
# A sampler logs power / AICLK / heartbeat / thermal-trip count every 15 s for the whole run (telemetry.tsv).
# grade_glx.sh does the pod watch (foreign holder, login, claim -> stop). Only `tt-smi -r CHIP` is ever used.
set -u
ROW=/home/ttuser/bzg/bzg-cg-grade
CHIP=${CHIP:-24}
TREE=$ROW/tt-bio RUN=$ROW/run1 PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
IN=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512
S=$RUN/status; mkdir -p $RUN
cd $TREE || exit 1
NODE=$(PYTHONPATH=$TREE $PY -c "from tt_bio.runtime import umd_index_to_dev_node as f; print(f()[$CHIP])")
SYS="/sys/class/tenstorrent/tenstorrent!$NODE"; HW=$(ls -d $SYS/device/hwmon/hwmon* | head -1)
st() { echo "$(date -u +%FT%TZ) $*" >> $S; }
hb() { cat "$SYS/tt_heartbeat"; }
reset() {
  st "reset $1"
  env PATH=/home/ttuser/bzg/env/bin:$PATH flock -w 600 /tmp/bzg-reset.lock timeout 300 tt-smi -r $CHIP >> $RUN/reset.log 2>&1
  st "  tt-smi -r rc=$?"   # rc 1 from box re-discovery is not a failed reset on .33 (bzg-power-floor 3954e7ca8e)
  local a b
  for i in $(seq 40); do
    sleep 5; a=$(hb); sleep 3; b=$(hb)
    if [ "$a" != 4294967295 ] && [ "$b" != 4294967295 ] && [ "$b" -gt "$a" ] 2>/dev/null; then st "  heartbeat climbs $a -> $b after $((i * 8)) s"; return 0; fi
  done
  st "  HEARTBEAT DEAD after reset ($a $b)"; return 1
}
sampler() {
  echo -e "t\tW\taiclk\tVcore\tT\theartbeat\ttherm_trip" > $RUN/telemetry.tsv
  while :; do
    echo -e "$(date -u +%FT%TZ)\t$(($(cat $HW/power1_input) / 1000000))\t$(cat $SYS/tt_aiclk)\t$(cat $HW/in0_input)\t$(($(cat $HW/temp1_input) / 1000))\t$(hb)\t$(cat $SYS/tt_therm_trip_count)" >> $RUN/telemetry.tsv
    sleep 15
  done
}
arm() {  # arm NAME SEED WARM [env...]
  local name=$1 seed=$2 warm=$3; shift 3
  st "arm $name seeds $seed+$warm start"
  env "$@" ROW=$ROW TREE=$TREE DATA=$ROW/spd-data RUN=$RUN CHIPS=$CHIP XCHECK=0 ARMS=$name IN=$IN \
    EXTRA="--seed $seed --warm $warm" bash perf/bzg_precision/grade_glx.sh >> $RUN/grade_$name.log 2>&1
  local rc=$?
  st "arm $name rc=$rc done=$([ -s $RUN/$name/c$CHIP/done ] && echo 1 || echo 0) reps=$(cat $RUN/$name/c$CHIP/bench.jsonl 2>/dev/null | wc -l)"
  [ -s $RUN/STOPPED ] && { st "STOPPED: $(cat $RUN/STOPPED)"; return 3; }
  [ -s $RUN/$name/c$CHIP/done ]
}
exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 900 9 || { st "chip lock busy"; exit 2; }
st "start chip=$CHIP node=$NODE rev=$(cat REV)"
sampler & SP=$!; trap "kill $SP 2>/dev/null" EXIT
reset pre-n0 && arm n0 101 7 TT_BIO_BH_CLOCK_GATING=0 || exit 1
reset pre-cg && arm cg 101 7 || exit 1
arm soak 109 8 || exit 1
reset post-soak || exit 1
st "scoring"
$GPY perf/spd/grade.py $RUN --base n0 --test cg --mode normal --data $ROW/spd-data --out $ROW/grade_cg.md > $ROW/grade_cg.log 2>&1
st "grade rc=$? -> $ROW/grade_cg.md"
st "end"
