#!/bin/bash
# chain.sh CHIP W1 W2: step_bubble at width W1 then W2 on one chip, diff_lanes off (single trace per width)
D=/home/ttuser/bzg/bzg-diff-deep; C=$1; shift
for W in "$@"; do
  TT_BIO_LEVERS=-diff_lanes bash $D/run_py.sh b${W}_c$C $C perf/bzg_census_main78/step_bubble.py --batch $W
done
echo "CHAIN DONE $(date -u +%FT%TZ)" > $D/out/chain_c$C.done
