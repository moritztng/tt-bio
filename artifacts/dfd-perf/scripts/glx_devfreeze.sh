#!/bin/bash
# dfd-perf: the frozen-sample sweep at the host's seeds, on a Galaxy chip (D-dfd-orch-133).
# Numerics only, no timing. Head f4b14772a in ~/dfd/tt-bio-gate, tile form, chip 25 = node 17.
chip=25
node=17
OUT=$HOME/dfd/out
T=$HOME/dfd/tt-bio-gate
N=glx_devfreeze
[ -e $HOME/fleet/HANDBACK ] && exit 0
exec 9>$OUT/$N.runlock
flock -n 9 || exit 0
. $HOME/dfd/winwait.sh
log() { echo "$N: $* $(date -u +%FT%TZ)" >> $OUT/$N.log; }
export DFD_CKPT=$HOME/dfd/data/ckpt/extracted
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_BIO_LEASE_HOLDER=worker:dfd-perf
export PYTHONPATH=$T
export DFD_FREEZE_REC=$HOME/dfd-eval/pb/posebusters_benchmark_set/5SAK_ZRY/5SAK_ZRY_protein.pdb
PY=$HOME/fleet/env/bin/python
CLK=/sys/class/tenstorrent/tenstorrent\!$node/tt_aiclk
cd $T || exit 1
( while :; do echo "$(date -u +%FT%TZ) $(cat $CLK 2>/dev/null) $(cut -d' ' -f1 /proc/loadavg)"; sleep 5; done ) >> $OUT/$N.aiclk 2>/dev/null &
clk=$!
trap 'kill $clk 2>/dev/null' EXIT
# 6ZK5_IMH first: the 2-in-30 ligand, and seed 109 is where the host network went non-finite.
run_leg() {
  lig=$1; seed0=$2; nseeds=$3; budget=$4
  winwait 600
  if fuser -s /dev/tenstorrent/$node 2>/dev/null; then log "node $node busy, skipping $lig"; return; fi
  log "start $lig seeds $seed0+$nseeds head $(git rev-parse --short HEAD) load $(cut -d' ' -f1 /proc/loadavg)"
  timeout $budget $PY $HOME/dfd/hostfreeze.py --device tt --only $lig --seed0 $seed0 \
    --seeds $nseeds --unseeded 0 --dir $OUT/glx_devfreeze_poses \
    --out $OUT/glx_devfreeze_$lig.json >> $OUT/$N.log 2>&1
  log "$lig rc=$?"
}
run_leg 6ZK5_IMH 100 10 2400
run_leg 7AFX_R9K 0 19 2400
log "aiclk during: $(cut -d' ' -f2 $OUT/$N.aiclk | sort -n | uniq -c | tr '\n' ' ')"
log done
