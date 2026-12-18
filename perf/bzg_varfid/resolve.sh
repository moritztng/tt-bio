#!/bin/bash
# bzg-variant-fidelity step 1b: resolve the two variant-scoped arms, which 6 pairs could not.
#
# The ceiling run (out/abba_*.json, 22:04-22:40Z, pre-powercap) put both arms near -0.04 s/fold with a CI
# three times the effect: `trimul_gin_hifi2_sn` -0.0384 [-0.1008, +0.0239], `triatt_lofi_sn` -0.0074
# [-0.1438, +0.1289] whose last quad ran while host load went 2.5 -> 20. Drift-cancelled by ABBA quad
# (abba_stat.py) the same legs read -0.0384 [-0.0936, +0.0168] over 3 quads (-0.064, -0.026, -0.025) and,
# dropping the dirty quad, -0.041 over 2. So neither arm is dead and neither is proven; the decision needs
# more quads on a quieter host.
#
# Three arms, strictly serial on one chip, every leg behind /tmp/bzg-timing.lock:
#   stack   shipped vs +trimul_gin_hifi2_sn+triatt_lofi_sn  -- THE decision. The brief grades the stack, so
#           the stack is what has to clear the 0.03 s/fold floor; two ~-0.04 arms that compose give ~-0.08,
#           which 12 pairs resolve comfortably, and one that does not compose shows up here as ~-0.04.
#   gh2sn   shipped vs +trimul_gin_hifi2_sn                 -- attribution for the stack.
#   tlsn    shipped vs +triatt_lofi_sn                      -- attribution, and a clean replacement for the
#           ceiling run's load-poisoned quad.
#
# All legs run under the 160 W per-chip cap (bzg-powercap-160w, in force since 22:44:53Z), so NOTHING here
# may be paired with a leg from the 22:04-22:40Z ceiling run. AICLK is sampled during every leg either way.
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
T=$R/tt-bio
C=${CHIP:-14}
PAIRS=${PAIRS:-12}
MAXLOAD=${MAXLOAD:-12}
log() { echo "$(date -u +%FT%TZ) $*"; }

for job in "r_stack  --a= --b=+trimul_gin_hifi2_sn+triatt_lofi_sn" \
           "r_gh2sn  --a= --b=+trimul_gin_hifi2_sn" \
           "r_tlsn   --a= --b=+triatt_lofi_sn"; do
  set -- $job
  name=$1; shift
  g=$(bash /home/ttuser/bzg/census/guard.sh) || { log "refused: $g"; exit 3; }
  log "$name start"
  # --quiet-wait 2400: prefer a host under $MAXLOAD, but other BZG rows hold chips 3,4,10,11 all evening,
  # so after 40 min take the lock anyway and let abba_stat.py mark the dirty quads.
  bash $T/perf/bzg_varfid/leg.sh $name $C perf/bzg_varfid/ab_b8_fold.py \
    --pairs $PAIRS "$@" --max-load $MAXLOAD --quiet-wait 2400 --out $R/out/abba_$name.json
  log "$name rc=$?"
done
log "RESOLVE DONE"
