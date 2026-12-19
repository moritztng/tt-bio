#!/bin/bash
# bxf-of3 stack3arm1219: one served cell per mode. A = main 5d1ed24d2 (msaup on main), P = A + whole-tile PWA rows
# cf7a9c1a1, X = P + hostlap carrier (lookahead + shared prefetch, on by default) b59551868. W is a discarded warm run.
B=/home/ttuser/bxf; T=$B/of3-trees; O=$B/artifacts/stack3arm1219; H=$T/ff46eccd2
PY=/home/ttuser/bzg/env/bin/python3; mkdir -p $O
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
git -C $B/bxf-of3 fetch -q origin main wk/bxf-of3-pwapad-main wk/bxf-of3-pwapad-hl
for s in 5d1ed24d2 cf7a9c1a1 b59551868; do [ -d $T/$s ] || git -C $B/bxf-of3 worktree add -q --detach $T/$s $s; done
echo "$(date -u +%FT%TZ) trees ready $(for s in 5d1ed24d2 cf7a9c1a1 b59551868; do git -C $T/$s rev-parse --short HEAD; done | tr '\n' ' ')" >> $O/chain.log
for spec in "0 fast" "19 normal"; do set -- $spec
  ( TT_METAL_CACHE=$B/bxf-of3/.metal-cache-c$1 bash $H/perf/bxf_of3/of3_served_cell.sh $1 $2 $O/$2 $H $PY $B/spd-data 16 \
      W=$T/5d1ed24d2 A1=$T/5d1ed24d2 P1=$T/cf7a9c1a1 X1=$T/b59551868 X2=$T/b59551868 P2=$T/cf7a9c1a1 A2=$T/5d1ed24d2 \
      > $O/c$1-$2.nohup 2>&1
    echo "$(date -u +%FT%TZ) c$1 $2 STACK3 DONE" >> $O/chain.log ) &
done
wait
