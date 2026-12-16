#!/bin/bash
# Precision-lever screen on the page cell (cdk2x2_512), card $CARD (default 0, the granted card).
#  B: leave-one-out on the BH FAST set: does each precision lever pay where fast already runs it?
#  C: new precision levers on the BH NORMAL set.
# One xmodel_ab process per lever, --ab-lever pairs (ABBA), 3 pairs, traced (shipped default), under benchlock.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
OUT=$WT/perf/bzx_precision/screen
WAIT_PID=${WAIT_PID:-}
CARD=${CARD:-0}
mkdir -p $OUT; cd $WT
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
run(){ # label, extra args...
  local label=$1; shift
  [ -s $OUT/$label.json ] && return
  echo "$(date -u +%FT%TZ) start $label"
  TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
  /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- \
    timeout 1800 /home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT \
      --size 512 --trace --repeat 3 --label $label --out $OUT/$label/$label.json "$@"
  echo "$(date -u +%FT%TZ) end $label rc=$?"
  [ -s $OUT/$label/$label.json ] && cp $OUT/$label/$label.json $OUT/$label.json
}
for l in opm_b8 diffusion_bf16 acc_off transition_b8 trimul_gin trimul_t1,trimul_t2; do
  run f_${l//,/+} --fast --ab-lever $l
done
for l in trunk_hifi2 triatt_ln_b8,triatt_ln_b8g trimul_gin transition_b8 acc_off; do
  run n_${l//,/+} --ab-lever $l
done
echo "$(date -u +%FT%TZ) screen done"
