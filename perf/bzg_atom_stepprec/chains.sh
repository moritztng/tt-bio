#!/bin/bash
# chains.sh: the ceiling run, one chain per booked chip, arm order rotated so each arm sits at every position.
P=/home/ttuser/bzg/bzg-dit-atom-stepprec; cd $P/tt-bio || exit 5
S=perf/bzg_atom_stepprec
setsid nohup bash $S/price.sh 3  n0 ah2 alf alf ah2 n0 > $P/out/chain_c3.log 2>&1 < /dev/null &
setsid nohup bash $S/price.sh 4  ah2 alf n0 n0 alf ah2 > $P/out/chain_c4.log 2>&1 < /dev/null &
setsid nohup bash $S/price.sh 10 alf n0 ah2 ah2 n0 alf > $P/out/chain_c10.log 2>&1 < /dev/null &
setsid nohup bash $S/price.sh 11 n0 alf ah2 ah2 alf n0 > $P/out/chain_c11.log 2>&1 < /dev/null &
echo launched $(date -u +%FT%TZ)
