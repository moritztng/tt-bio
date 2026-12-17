#!/bin/bash
# bzg-cg-grade on .33: release gate for TT_BIO_BH_CLOCK_GATING, detached.
#   grade (first chip of CHIPS):
#     1. reset, arm n0 = TT_BIO_BH_CLOCK_GATING=0 (main's runtime: dram split overlay, precompiled firmware),
#        11 truth complexes + l512, seeds 101-108 (88 graded folds)
#     2. reset, arm cg = default (gated), same 96 folds
#   soak (all CHIPS, inputs sharded by grade_glx.sh): reset, then gated, no reset, seeds 109-117 (108 folds)
#   then every chip is reset (heartbeat must climb) and the grade phase scores cg vs n0 with perf/spd/grade.py.
# Gating registers survive device close, so every leg starts from `tt-smi -r`.
#   CHIPS=24 bash run.sh                    one chip, grade then soak
#   CHIPS="0 2" PHASES=soak bash run.sh     soak only, on two chips at once
#   CHIPS=24 PHASES=det DET="n0 cg n0 cg" DIN=9TH6 bash run.sh
#                                           determinism legs (reset before each): does a digest follow the arm?
# A sampler logs power / AICLK / heartbeat / thermal-trip count per chip every 15 s (telemetry_c<chips>.tsv).
# grade_glx.sh does the pod watch (foreign holder, login, claim -> stop). Only `tt-smi -r CHIP` is ever used.
set -u
ROW=/home/ttuser/bzg/bzg-cg-grade
CHIPS=(${CHIPS:-24}) PHASES=${PHASES:-grade soak}
TREE=$ROW/tt-bio RUN=$ROW/run1 PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
IN=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512
TAG=c$(IFS=_; echo "${CHIPS[*]}")
S=$RUN/status; TEL=$RUN/telemetry_$TAG.tsv; mkdir -p $RUN
cd $TREE || exit 1
NODES=($(PYTHONPATH=$TREE $PY -c "from tt_bio.runtime import umd_index_to_dev_node as f; m = f(); print(*[m[c] for c in [$(IFS=,; echo "${CHIPS[*]}")]])"))
sys() { echo "/sys/class/tenstorrent/tenstorrent!${NODES[$1]}"; }   # by index into CHIPS
st() { echo "$(date -u +%FT%TZ) [$TAG] $*" >> $S; }
hb() { cat "$(sys $1)/tt_heartbeat"; }
reset() {  # reset PHASE: every chip of this run, heartbeat must climb on each
  local i a b ok k
  for i in "${!CHIPS[@]}"; do
    st "reset $1 chip ${CHIPS[$i]}"
    env PATH=/home/ttuser/bzg/env/bin:$PATH flock -w 600 /tmp/bzg-reset.lock timeout 300 tt-smi -r ${CHIPS[$i]} >> $RUN/reset.log 2>&1
    st "  tt-smi -r rc=$?"   # rc 1 from box re-discovery is not a failed reset on .33 (bzg-power-floor 3954e7ca8e)
    ok=0
    for k in $(seq 40); do
      sleep 5; a=$(hb $i); sleep 3; b=$(hb $i)
      if [ "$a" != 4294967295 ] && [ "$b" != 4294967295 ] && [ "$b" -gt "$a" ] 2>/dev/null; then
        st "  heartbeat climbs $a -> $b after $((k * 8)) s"; ok=1; break
      fi
    done
    [ $ok = 1 ] || { st "  HEARTBEAT DEAD after reset chip ${CHIPS[$i]} ($a $b)"; return 1; }
  done
}
sampler() {  # hwmon is renumbered by every reset, so resolve it per sample; a failed read logs '-', never kills the loop
  echo -e "t\tchip\tW\taiclk\tVcore\tT\theartbeat\ttherm_trip" > $TEL
  rd() { cat "$1" 2>/dev/null || echo -; }
  while :; do
    for i in "${!CHIPS[@]}"; do
      local s hw w t; s=$(sys $i); hw=$(ls -d $s/device/hwmon/hwmon* 2>/dev/null | head -1)
      w=$(rd $hw/power1_input) t=$(rd $hw/temp1_input)
      [ "$w" != - ] && w=$((w / 1000000)); [ "$t" != - ] && t=$((t / 1000))
      echo -e "$(date -u +%FT%TZ)\t${CHIPS[$i]}\t$w\t$(rd $s/tt_aiclk)\t$(rd $hw/in0_input)\t$t\t$(rd $s/tt_heartbeat)\t$(rd $s/tt_therm_trip_count)" >> $TEL
    done
    sleep 15
  done
}
arm() {  # arm NAME SEED WARM [env...]: one grade_glx.sh call over all CHIPS (it shards the inputs)
  local name=$1 seed=$2 warm=$3 c n=0; shift 3
  st "arm $name seeds $seed+$warm start"
  # grading reads CIFs + bench.jsonl digests only; the 38 MB coords .pt per fold filled .33's disk at 12:49Z
  env "$@" ROW=$ROW TREE=$TREE DATA=$ROW/spd-data RUN=$RUN CHIPS="${CHIPS[*]}" XCHECK=0 ARMS=$name IN=$IN \
    EXTRA="--seed $seed --warm $warm --no-coords" bash perf/bzg_precision/grade_glx.sh >> $RUN/grade_${name}_$TAG.log 2>&1
  local rc=$?
  for c in "${CHIPS[@]}"; do [ -s $RUN/$name/c$c/done ] && n=$((n + 1)); done
  st "arm $name rc=$rc chips_done=$n/${#CHIPS[@]} reps=$(cat $RUN/$name/c*/bench.jsonl 2>/dev/null | wc -l)"
  [ -s $RUN/STOPPED ] && { st "STOPPED: $(cat $RUN/STOPPED)"; return 3; }
  [ $n = ${#CHIPS[@]} ]
}
fd=9; for c in "${CHIPS[@]}"; do
  eval "exec $fd> /tmp/bzg-chip-$c.lock"; flock -w 900 $fd || { st "chip $c lock busy"; exit 2; }; fd=$((fd + 1))
done
st "start phases='$PHASES' chips=${CHIPS[*]} nodes=${NODES[*]} rev=$(cat REV) disk free $(df -h --output=avail $ROW | tail -1)"
sampler & SP=$!; trap "kill $SP 2>/dev/null" EXIT
case " $PHASES " in *" grade "*)
  reset pre-n0 && arm n0 101 7 TT_BIO_BH_CLOCK_GATING=0 || exit 1
  reset pre-cg && arm cg 101 7 || exit 1 ;;
esac
case " $PHASES " in *" det "*)  # legs det<k>_<arm>, seeds 101-102 of DIN, every leg from a fresh reset
  IN=${DIN:-9TH6} k=0
  for a in ${DET:-n0 cg n0 cg}; do
    k=$((k + 1)); g=  # jit: ungated but JIT-built firmware like cg, separates the gating from the firmware build
    case $a in n0) g=TT_BIO_BH_CLOCK_GATING=0 ;; jit) g="TT_BIO_BH_CLOCK_GATING=0 TT_METAL_DISABLE_PRECOMPILED_FW=1" ;; esac
    reset pre-det$k && arm det${k}_$a 101 1 $g || exit 1
  done ;;
esac
case " $PHASES " in *" soak "*)
  case " $PHASES " in *" grade "*) ;; *) reset pre-soak || exit 1 ;; esac
  arm soak 109 8 || exit 1 ;;
esac
reset post || exit 1
case " $PHASES " in *" grade "*)
  st "scoring"
  $GPY perf/spd/grade.py $RUN --base n0 --test cg --mode normal --data $ROW/spd-data --out $ROW/grade_cg.md > $ROW/grade_cg.log 2>&1
  st "grade rc=$? -> $ROW/grade_cg.md" ;;
esac
st "end"
