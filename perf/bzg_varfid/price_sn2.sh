#!/bin/bash
# bzg-variant-fidelity: confirm the sn price on a quiet host, one ABBA at a time.
#
# The first pair of sn ABBAs ran while other rows loaded the host (load 46 -> 8 across the two runs) and
# came out ordered but not coherent: chip 28 put sn level with main as shipped, chip 30 put sn 0.077-0.092
# s/fold ahead of `-triatt_lofi`, which is MORE than the whole lever is worth (0.0493 on chip 28 at 18:37Z).
# So repeat both pairings with the chips swapped and nothing else folding:
#   chip 28  -triatt_lofi vs sn   -- the headline, on the same chip the 0.0493 full-lever price was taken
#   chip 30  main as shipped vs sn
# Strictly serial: a fold on a second chip is itself host load, and host load is what moved the first pair.
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
T=$R/tt-bio
SN=-triatt_lofi+triatt_lofi_sn
log() { echo "$(date -u +%FT%TZ) $*"; }

g=$(bash /home/ttuser/bzg/census/guard.sh) || { log "refused: $g"; exit 3; }

bash $T/perf/bzg_varfid/leg.sh recov_sn_c28 28 perf/bzg_varfid/ab_b8_fold.py \
  --pairs 6 --a=-triatt_lofi --b=$SN --max-load 24 --out $R/out/abba_recov_sn_c28.json
log "recov_sn_c28 rc=$?"

g=$(bash /home/ttuser/bzg/census/guard.sh) || { log "refused: $g"; exit 3; }
bash $T/perf/bzg_varfid/leg.sh sn_c30 30 perf/bzg_varfid/ab_b8_fold.py \
  --pairs 6 --b=$SN --max-load 24 --out $R/out/abba_sn_c30.json
log "sn_c30 rc=$?"
log "PRICE2 DONE"
