#!/bin/bash
# bzg-variant-fidelity: the node-scoped arm PASSed the 88-fold cropped-512 gate, so price it and grade it against
# the full lever it replaces.
#
# 1. sn vs lofi on the folds already on disk (KLJOULES rule: a recovery arm is also graded against the arm it
#    is meant to rescue). Host only, no chip.
# 2. Two 6-pair B=8 ABBAs, each on its own chip, the same two pairings the lx price table used:
#      chip 28  main as shipped  vs sn   -- what the scoped arm still gives up
#      chip 30  -triatt_lofi     vs sn   -- what it buys back over the fallback
#    ab_b8_fold.py holds /tmp/bzg-timing.lock around its pairs, so the two never time against each other.
#    Chip 29 is skipped: bzg-dit-stepprec started a fold on it at 21:08Z.
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
T=$R/tt-bio
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
DATA=$R/spd-data
SN=-triatt_lofi+triatt_lofi_sn
log() { echo "$(date -u +%FT%TZ) $*"; }

g=$(bash /home/ttuser/bzg/census/guard.sh) || { log "refused: $g"; exit 3; }

cd $T || exit 1
$GPY perf/spd/grade.py $R/grade/runA $R/grade/runB --base lofi --test sn --mode normal --data $DATA \
  --out $R/grade/grade_512_sn_vs_lofi.md > $R/grade/grade_512_sn_vs_lofi.log 2>&1
log "grade_512_sn_vs_lofi rc=$?"

bash $T/perf/bzg_varfid/leg.sh sn_c28 28 perf/bzg_varfid/ab_b8_fold.py \
  --pairs 6 --b=$SN --out $R/out/abba_sn_c28.json & P28=$!
bash $T/perf/bzg_varfid/leg.sh recov_sn_c30 30 perf/bzg_varfid/ab_b8_fold.py \
  --pairs 6 --a=-triatt_lofi --b=$SN --out $R/out/abba_recov_sn_c30.json & P30=$!
wait $P28; log "sn_c28 rc=$?"
wait $P30; log "recov_sn_c30 rc=$?"
log "PRICE DONE"
