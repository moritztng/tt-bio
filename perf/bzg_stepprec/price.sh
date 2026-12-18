#!/bin/bash
# price.sh CHIP ARM [ARM...]: price the token-DiT low-fidelity stack at the width the ship cell serves (B=8),
# by pure device replay, not by whole folds. The step-scoped schedule this row builds can only capture a
# FRACTION of the full-schedule delta (every step costs the same, so switching at step K keeps K/200 of it),
# so the full-schedule delta at B=8 is the ceiling. CEILING.md: price before building.
#   n0  shipped Blackhole normal set (diff_lanes off; it is a no-op below 16 folds anyway)
#   lo  + dit_hifi2 + dit_mask8 + dit_w8 + dit_qkvf_h2   (the whole token-DiT low-fidelity stack, --fast's)
#   h2  + dit_hifi2 + dit_mask8      (fidelity/mask half alone)
#   w8  + dit_w8                     (bfp8 weight-cache half alone)
#   q2  + dit_qkvf_h2                (token SDPA at HiFi2 alone)
P=/home/ttuser/bzg/bzg-dit-stepprec; C=$1; shift
n=0
for A in "$@"; do
  [ -e $P/STOPPED ] && { echo "STOPPED, chain c$C out"; exit 3; }
  n=$((n+1))
  case $A in
    n0) LV="-diff_lanes" ;;
    lo) LV="-diff_lanes+dit_hifi2+dit_mask8+dit_w8+dit_qkvf_h2" ;;
    h2) LV="-diff_lanes+dit_hifi2+dit_mask8" ;;
    w8) LV="-diff_lanes+dit_w8" ;;
    q2) LV="-diff_lanes+dit_qkvf_h2" ;;
    *) echo "unknown arm $A"; exit 2 ;;
  esac
  TT_BIO_LEVERS=$LV bash $P/run_py.sh "p${n}_${A}_c$C" $C perf/bzg_census_main78/step_bubble.py --batch 8
done
echo "CHAIN DONE $(date -u +%FT%TZ)" > $P/out/chain_c$C.done
