#!/bin/bash
# bxf-rfd4 pass 7: the structural and binder grade of the four-lever trimul stack, as a stack,
# at the cell's own 336-token shape. Untimed, so it runs on qb1 card 0 instead of queueing for
# the qb2 benchlock. Both arms run in one chip session, paired seed for seed; the stack is
# graded as a stack, never by summing legs.
#   usage: run.sh [card]
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
R=$WT/artifacts/bxf-rfd4/grade1
C=${1:-0}
export PY=/home/ttuser/tt-bio-dev/env/bin/python3
export SPEC=$WT/perf/dsfix/fixtures/rfd4_S336.yaml
export W=$HOME/rfd4-bundle
export LOCK=$HOME/spd_qb1_card0.lock
export HOLDER=worker:bxf-rfd4
export SEEDS=31
export ARMS="base: stack:+trimul_t1_fgmask,+trimul_t1_stats,+trimul_t2_psig,+trimul_t1b8_near"
cd $WT || exit 1
echo $$ > $R/pid
echo "=== $(date -u +%FT%TZ) device leg, card $C, sha $(git rev-parse --short HEAD)" >> $R/run.log
bash perf/rfd4/bat/grade620.sh "$C" "$R" device >> $R/run.log 2>&1
echo "=== $(date -u +%FT%TZ) device rc=$? ; grade leg" >> $R/run.log
OURS=stack REF=base bash perf/rfd4/bat/grade620.sh "$C" "$R" grade >> $R/run.log 2>&1
echo "=== $(date -u +%FT%TZ) grade rc=$? finished" >> $R/run.log
