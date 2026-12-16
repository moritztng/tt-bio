#!/bin/bash
# Row bzg-dit-fuse, one detached chain on .33 (chips 16-19 are this row's):
#   1. wait for the full-width bzg-scale32-full window to report (campaign rule: no chip work before it);
#   2. count the diffusion step's device programs on chip 17, default and with the fusion stack (no timing lock);
#   3. the traced cfcb_512 A/B of the whole stack on chip 16, then of P1+P2 alone, each under the timing lock.
# Nothing here opens a device before step 1 is satisfied. Log: $ROW/chain.log.
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dit-fuse}; T=$ROW/tt-bio
WIN=${WIN:-/home/ttuser/bzg/bzg-scale32-full/out/full30.json}
F2=${F2:-dit_gres,dit_shard,dit_fc123g,atom_mod}
F1=${F1:-dit_gres,dit_shard,dit_fc123g}
cd "$T" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

for i in $(seq 1 90); do
  [ -s "$WIN" ] && ! pgrep -f bzg_scale32/server.py > /dev/null && break
  log "waiting for the full-width window (json=$([ -s "$WIN" ] && echo 1 || echo 0) server=$(pgrep -cf bzg_scale32/server.py))"
  sleep 60
done
[ -s "$WIN" ] || { log "window never reported, chain stops"; exit 2; }
log "window reported, chips 16-19 open for this row"

CHIP=17 SPEC= TAG=base bash perf/bzg_dit_fuse/count.sh >> "$ROW/out/count_base.log" 2>&1
log "count base rc=$?"
CHIP=17 SPEC="$F2" TAG=stack bash perf/bzg_dit_fuse/count.sh >> "$ROW/out/count_stack.log" 2>&1
log "count stack rc=$?"

CHIP=16 SPEC="$F2" REP=${REP:-5} TAG=tr_f2 bash perf/bzg_dit_fuse/ab.sh >> "$ROW/out/ab_f2.log" 2>&1
log "A/B F2 rc=$?"
CHIP=16 SPEC="$F1" REP=${REP:-5} TAG=tr_f1 bash perf/bzg_dit_fuse/ab.sh >> "$ROW/out/ab_f1.log" 2>&1
log "A/B F1 rc=$?"
log "chain done"
