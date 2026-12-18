#!/bin/bash
# bxf-of3: same chunked filler as fill.sh, but the engine comes from an overlay tree whose
# openfold3_atom_transformer.py is reverted to a836151af (pre-9462d4b1a). This is the base-vs-base
# arm that grades the DRAM-move free guard in its own right: the fix changes DEFAULT 512-token output.
CARD=$1; ARM=$2; SPEC=$3; INPUTS=$4; CHUNK=${5:-2}
G=$HOME/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
WT=$HOME/.coworker/wt/bxf-of3
PRE=$HOME/bxf-of3-prefix
PY=$HOME/tt-bio-dev/env/bin/python3
log() { echo "$(date -u +%FT%TZ) fillpre[$ARM c$CARD]: $*" >> $G/coord.log; }
cd $WT || exit 3
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3 TT_BIO_LEASE_TIMEOUT=900
resets=0
END=$(( $(date +%s) + 14400 ))
for pass in $(seq 1 40); do
  [ "$(date +%s)" -gt "$END" ] && { log "4 h budget spent, stopping"; break; }
  miss=$(python3 perf/bxf_of3/grade_gaps.py "$G" --inputs "$INPUTS" | awk -v a="$ARM" '$1==a && $4!="short=-"{sub(/^short=/,"",$4); print $4; exit}')
  if [ -z "$miss" ]; then
    [ -d "$G/$ARM" ] && { log "complete after $((pass-1)) passes"; break; }
    miss=$INPUTS
  fi
  before=$(python3 perf/bxf_of3/grade_gaps.py "$G" --inputs "$INPUTS" | awk -v a="$ARM" '$1==a{sub(/^reps=/,"",$3); print $3}'); before=${before:-0}
  chunk=$(echo "$miss" | cut -d, -f1-$CHUNK)
  log "pass $pass: filling $chunk (have $before)"
  PYTHONPATH=$PRE:$WT $PY perf/spd/bench.py --model openfold3 --out "$G/$ARM/c$CARD" --chip $CARD \
      --arm "$SPEC" --inputs "$chunk" --seed 101 --warm 3 >> "$G/$ARM.log" 2>&1
  rc=$?
  after=$(python3 perf/bxf_of3/grade_gaps.py "$G" --inputs "$INPUTS" | awk -v a="$ARM" '$1==a{sub(/^reps=/,"",$3); print $3}'); after=${after:-0}
  log "pass $pass: rc=$rc reps $before -> $after"
  if [ "$after" = "$before" ]; then
    resets=$((resets+1))
    [ "$resets" -gt 3 ] && { log "3 resets did not revive card $CARD, stopping (cardblock evidence)"; break; }
    log "no progress, resetting card $CARD (reset $resets)"
    timeout 150 $HOME/.local/bin/tt-smi -r $CARD >> "$G/$ARM.log" 2>&1
    sleep 20
  fi
  sleep 10
done
log "FILL DONE"
