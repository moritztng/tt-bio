#!/bin/bash
# One paired lever A/B for bzg-trunk-roof2 on one .33 Galaxy chip.
#
#   bash perf/bzg_roof2/leg.sh <chip> <levers> <tag> [repeat]
#
# Three locks, each for a failure this campaign has already paid for:
#   /tmp/bzg-chip-<n>.lock   held across the reset AND the folds, so no sibling resets a chip mid-fold
#                            (bzg-precision's two SIGBUS crashes in read_completion_queue were exactly that).
#   /tmp/bzg-reset.lock      serialises `tt-smi -r` across rows (two concurrent resets left chips at ARC 0xffffffff,
#                            TRIMULFLOW.md 14:23Z).
#   /tmp/bzg-timing.lock     one timing leg on the box at a time: the census measured 1.7x stretch at 9 processes
#                            at the same AICLK, so an unlocked leg is a VOID number, not a slow one.
# Host guard before the launch and every 10 min during the run (guard.sh); the AICLK is sampled inside every fold by
# the harness, which is the only clock reading that counts.
set -u
CHIP=$1; LEV=$2; TAG=$3; REP=${4:-5}
ROW=/home/ttuser/bzg/bzg-trunk-roof2; T=$ROW/tt-bio
mkdir -p $ROW/out

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { echo "$(date -u +%FT%TZ) $TAG: chip $CHIP busy for 2 h, giving up"; exit 4; }

cd $ROW
flock -w 1800 /tmp/bzg-reset.lock env PATH=/home/ttuser/bzg/env/bin:$PATH \
  timeout 300 tt-smi -r $CHIP >> $ROW/out/${TAG}_reset.log 2>&1

# taskset pins the process to one core and its SMT sibling, as the brief's recipe says, so two legs never
# share a core; OMP 2 matches the thread cap the census measured (24.0 -> 11.7 s of CPU a fold).
cd $T
flock -w 14400 /tmp/bzg-timing.lock \
  taskset -c $CHIP,$((CHIP+32)) \
  env TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-trunk-roof2 \
      TT_METAL_CACHE=$ROW/mcache/c$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
    timeout 7200 /home/ttuser/bzg/env/bin/python perf/of3_4xpd/xmodel_ab.py \
      --model boltz2 --size 512 --target cfcb --tree $T --repeat $REP --label $TAG \
      --ab-lever $LEV --out $ROW/out/$TAG.json >> $ROW/out/$TAG.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) $TAG rc=$rc" >> $ROW/out/legs.log
exit $rc
