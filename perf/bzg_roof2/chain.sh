#!/bin/bash
# bzg-trunk-roof2 chain: the K4 legs, serial on one chip, with the charter's host guard running beside them.
#
#   nohup setsid bash perf/bzg_roof2/chain.sh <chip> > out/chain.log 2>&1 &
#
# The guard runs every 10 min in its own loop and KILLS the chain the moment .33 goes dirty, because the charter's
# rule is "stop chip work within 60 s" and a rule that depends on an agent being awake is not a rule.
set -u
CHIP=${1:-4}
ROW=/home/ttuser/bzg/bzg-trunk-roof2; T=$ROW/tt-bio
mkdir -p $ROW/out
cd $T

bash perf/bzg_roof2/guard.sh >> $ROW/out/guard.log 2>&1 || {
  echo "$(date -u +%FT%TZ) chain: .33 DIRTY before launch, nothing started"; exit 3; }

( while sleep 600; do
    bash $T/perf/bzg_roof2/guard.sh >> $ROW/out/guard.log 2>&1 || {
      echo "$(date -u +%FT%TZ) GUARD TRIPPED, killing the chain" >> $ROW/out/guard.log
      touch $ROW/out/GUARD_TRIPPED
      pkill -P $$ ; kill -TERM -$$ ; exit 3; }
  done ) &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

# W1 first: bit-identical by construction, so its only question is timing and a win needs no grade.
bash perf/bzg_roof2/leg.sh $CHIP ws_psilu w1_psilu 5
# W2: moves numerics (in-kernel LN prologue), so a win goes to STACKS.md, not to the normal set.
bash perf/bzg_roof2/leg.sh $CHIP ws_ln_resid w2_lnresid 5
echo "$(date -u +%FT%TZ) chain done" >> $ROW/out/legs.log
