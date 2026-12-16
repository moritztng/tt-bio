#!/bin/bash
# Process-level precision screen on the page cell (cdk2x2_512). screen.sh toggled levers per fold, but acc_off,
# trunk_hifi2, transition_b8, diffusion_bf16 and trimul_gin are read when the model is built, so those in-process
# A/Bs folded one model twice (identical CIFs). Here every arm is its own process with TT_BIO_LEVERS set at build.
# Two rounds, the second in reverse order, 3 warm folds an arm, traced (shipped default), under benchlock.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
OUT=$WT/perf/bzx_precision/screen2
CARD=${CARD:-2}
mkdir -p $OUT; cd $WT
[ -n "${WAIT_PID:-}" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
ARMS=${ARMS:-"F: F-acc_off:-acc_off F-diffusion_bf16:-diffusion_bf16 F-transition_b8:-transition_b8 F-trimul_gin:-trimul_gin
N: N+trunk_hifi2:+trunk_hifi2 N+acc_off:+acc_off N+transition_b8:+transition_b8"}
run(){ # label, lever spec, round
  local label=$1 spec=$2 r=$3 fast=
  [ "${label:0:1}" = F ] && fast=--fast
  local tag=${label}_r$r
  [ -s $OUT/$tag.json ] && return
  echo "$(date -u +%FT%TZ) start $tag spec=${spec:-default}"
  TT_BIO_LEVERS=$spec TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
  /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- \
    timeout 1200 /home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT \
      --size 512 --trace --repeat 3 --label $tag --out $OUT/$tag/$tag.json $fast
  echo "$(date -u +%FT%TZ) end $tag rc=$?"
  [ -s $OUT/$tag/$tag.json ] && cp $OUT/$tag/$tag.json $OUT/$tag.json
}
for a in $ARMS; do run ${a%%:*} "${a#*:}" 1; done
for a in $(echo $ARMS | tr " " "\n" | tac); do run ${a%%:*} "${a#*:}" 2; done
echo "$(date -u +%FT%TZ) screen2 done"
