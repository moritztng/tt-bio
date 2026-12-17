#!/bin/bash
# price.sh CHIP ARM [ARM...]: the device ceiling of a step-scoped precision switch on the REST of the per-step
# diffusion math (atom encoder + decoder, the single conditioner, the diffusion module's own linears), by pure
# 200-step device replay at B=8 (step_bubble.py), before any switch is built (CEILING.md: price first).
# A switch at step K keeps K/200 of the full-schedule delta, so the full-schedule delta is the ceiling.
#   n0   shipped Blackhole normal set (diff_lanes off; a no-op below 16 folds)
#   ah2  + atom_hifi2   those modules at HiFi2, fp32 accumulation kept (the token-DiT class's fidelity)
#   alf  + atom_lofi    the same at LoFi: an upper bound no grade would pass, priced only to bound the class
P=/home/ttuser/bzg/bzg-dit-atom-stepprec; C=$1; shift
n=0
for A in "$@"; do
  [ -e $P/STOPPED ] && { echo "STOPPED, chain c$C out"; exit 3; }
  n=$((n+1))
  case $A in
    n0) LV="-diff_lanes" ;;
    ah2) LV="-diff_lanes+atom_hifi2" ;;
    alf) LV="-diff_lanes+atom_lofi" ;;
    *) echo "unknown arm $A"; exit 2 ;;
  esac
  TT_BIO_LEVERS=$LV bash $P/run_py.sh "p${n}_${A}_c$C" $C perf/bzg_census_main78/step_bubble.py --batch 8
done
echo "CHAIN DONE $(date -u +%FT%TZ)" > $P/out/chain_c$C.done
