#!/usr/bin/env bash
# Lever A/B for the radial bond error: one case, one seed, one arm per lever set, all on one chip and one engine tree,
# through perf/mol1_quality/run_tt.sh (booking, card flock, AICLK log). Runs on the host holding the inputs (qb2).
#   bash ab.sh OUT CHIP OWNER CASE SEED ARM=LEVERS [ARM=LEVERS ...]
# LEVERS is a TT_BIO_LEVERS spec ("none" = every lever off). Grade: quant_model.py --measured OUT/ARM/opendde_v2_results_*/*/seed_*/predictions/*_sample_*.cif
set -uo pipefail
OUT=${1:?out}; CHIP=${2:?chip}; OWNER=${3:?owner}; CASE=${4:?case}; SEED=${5:?seed}; shift 5
K=$HOME/conf/opendde-v2; HERE=$(cd "$(dirname "$0")" && pwd); TREE=$(cd "$HERE/../../.." && pwd)
umask 077; mkdir -p "$OUT"
python3 -c 'import json,sys; json.dump({"paired":[{"id":sys.argv[2]}]}, open(sys.argv[1],"w"))' "$OUT/cases.json" "$CASE"
# Wait for the window here: run_tt.sh takes the card flock before it waits, which would starve the bookings ahead.
BOOK="python3 $HOME/spd/feed/book.py"
until $BOOK active "$CHIP" 2>/dev/null | tr " " "\n" | grep -qx "$OWNER"; do
  $BOOK list 2>/dev/null | grep -q "$OWNER .*cards [0-9,]*\b$CHIP\b" || { echo "$(date -u +%FT%TZ) no booking"; exit 3; }
  sleep 60
done
for spec in "$@"; do
  arm=${spec%%=*}; lev=${spec#*=}
  echo "$(date -u +%FT%TZ) ARM $arm levers=$lev"
  RUN_FLAGS="--book $OWNER --lock-wait 1800 --cases $OUT/cases.json" TT_BIO_TREE=$TREE TT_BIO_LEVERS=$lev \
    TT_BIO_LEASE_HOLDER=worker:$OWNER bash "$HERE/../quality/tt_arm.sh" B "$OUT/$arm" "$SEED" "$CHIP" \
    || echo "$(date -u +%FT%TZ) ARM $arm rc=$?"
done
echo "$(date -u +%FT%TZ) AB-DONE"
