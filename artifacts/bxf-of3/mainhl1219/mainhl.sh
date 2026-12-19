#!/bin/bash
# bxf-of3 mainhl1219: orchestrator's owed MET cell. A = LAW 1219AA baseline tree 74ede7350 (main as of 12-18),
# M = main b72e248c1 (msaup + pwapad landed), X = M + wk/bxf-hostlap (2ea828f46). W is a discarded warm run.
B=/home/ttuser/bxf; T=$B/of3-trees; O=$B/artifacts/mainhl1219; H=$T/ff46eccd2
PY=/home/ttuser/bzg/env/bin/python3; mkdir -p $O
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
git -C $B/bxf-of3 fetch -q origin main wk/bxf-of3-mainhl
for s in b72e248c1 2ea828f46; do [ -d $T/$s ] || git -C $B/bxf-of3 worktree add -q --detach $T/$s $s; done
echo "$(date -u +%FT%TZ) trees ready $(for s in 74ede7350 b72e248c1 2ea828f46; do git -C $T/$s rev-parse --short HEAD; done | tr '\n' ' ')" >> $O/chain.log
for spec in "0 fast" "19 normal"; do set -- $spec
  ( TT_METAL_CACHE=$B/bxf-of3/.metal-cache-c$1 bash $H/perf/bxf_of3/of3_served_cell.sh $1 $2 $O/$2 $H $PY $B/spd-data 16 \
      W=$T/74ede7350 A1=$T/74ede7350 M1=$T/b72e248c1 X1=$T/2ea828f46 X2=$T/2ea828f46 M2=$T/b72e248c1 A2=$T/74ede7350 \
      > $O/c$1-$2.nohup 2>&1
    echo "$(date -u +%FT%TZ) c$1 $2 MAINHL DONE" >> $O/chain.log ) &
done
wait
