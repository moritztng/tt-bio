#!/bin/bash
# Diffusion lever A/B on one qb2 Blackhole card (the p150a stand-in): an optional unit check, then fold arms run
# back to back on the same chip, coords digest per fold (run.py). Arm P runs probe.py (sections, then WCDIFF_VARIANTS
# toggled in-process with a step-output bit compare); every other arm has the probe off.
# Books CARD through the arbiter under OWNER and holds the card flock only while it runs. One owner per job:
# `book.py add` REPLACES an owner's booking, so two jobs under one owner steal each other's window.
# usage: bh_arms.sh OUT CARD OWNER LEVERS RUNS
#   LEVERS  comma list, the shipped set the census recorded (arm E runs exactly this)
#   RUNS    space list of SIZE:ARM, e.g. "512:P 512:E 512:G 512:E2 512:G2 256:E 256:G"
#   env ARM_<X>=lever[,lever]  levers added to LEVERS for arm X (and X2, X3: the trailing digit is the repeat)
#       CHECK="script.py [args]"  unit check under perf/opendde_v2/wcdiff, run first with OUT/<name>.jsonl
#       WCDIFF_VARIANTS, MINUTES (booking length, default 70)
O=$(readlink -f ${1:?out}); C=${2:?card}; OWN=${3:?owner}; LEV_E=${4:?levers}; RUNS=${5:?runs}
T=$(cd "$(dirname "$0")/../../.." && pwd); K=$HOME/conf/opendde-v2; PY=$K/ttbio-venv/bin/python
CK=$K/drop/opendde_v2_rc_bf16.pt; IN=$K/fair-tt/inputs; [ -d $IN ] || IN=$K/fairgpu/inputs/inputs
B="python3 $HOME/spd/feed/book.py"
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p $O; exec >> $O/arm.log 2>&1
. "$T/perf/opendde_v2/diffcost/cardok.sh"
echo "tree $(git -C $T rev-parse --short HEAD) card $C owner $OWN $(date -u +%FT%TZ) runs: $RUNS"
while :; do
  read s e < <($B add $OWN $C $((${MINUTES:-70} * 60)) --note "opendde-v2-wc-diffusion A/B $(basename $O)")
  busy=0; $B active $C --except $OWN >/dev/null 2>&1 && busy=1
  [ $(date +%s) -ge $s ] && [ $busy = 0 ] && break
  sleep 60
done
L=$(cardlock $C)
exec 9> "$L"; flock -w 1800 9 || { echo "lock busy $L $(date -u +%FT%TZ)"; $B rm $OWN; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
DEV="TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN"
if [ -n "$CHECK" ]; then
  set -- $CHECK; n=$(basename $1 .py); shift
  echo "$n start $(date -u +%FT%TZ)"
  env PYTHONPATH=$T $DEV timeout 900 $PY $T/perf/opendde_v2/wcdiff/$n.py $O/$n.jsonl "$@" > $O/$n.log 2>&1 9>&-
  echo "rc $? $n $(date -u +%FT%TZ)"
fi
for run in $RUNS; do
  S=${run%%:*}; A=${run#*:}; X=${A%%[0-9]*}; J=k512_9fm7.json; [ $S = 256 ] && J=k256_5sak.json; [ $S = 1024 ] && J=k1024_7wux.json
  P=0; [ $X = P ] && P=1
  v=ARM_$X; LV=$LEV_E${!v:+,${!v}}
  echo "$A-$S start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) levers +${!v:-none}"
  (cd $IN && env SPLIT_OUT=$O/wcdiff.jsonl SPLIT_ARM=$A-$S WCDIFF_PROBE=$P TT_BIO_LEVERS=$LV \
    PYTHONPATH=$T/perf/opendde_v2/wcdiff/site:$T $DEV timeout ${FOLD_TIMEOUT:-3000} \
    $PY $T/perf/mol1/fair/run.py --model opendde-v2 --input $J --size $S --chips $C --part p300c --firmware "$fw" --rounds 1 \
    --out $O/$A-$S --frozen-msa --checkpoint $CK --arm wcdiff-$A \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > $O/$A-$S.log 2>&1 9>&-)
  echo "rc $? $A-$S $(date -u +%FT%TZ)"
done
$B rm $OWN
echo DONE
