#!/bin/bash
# bzx-hostpath A/B chain. One arm pair per lever, in-process alternating, under benchlock on card 2.
WT=/home/ttuser/.coworker/wt/bzx-hostpath
OUT=$WT/perf/bzx_hostpath/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
mkdir -p "$OUT"
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-hostpath
log() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/chain.log"; }
run() {
  local step=$1; shift
  [ -f "$OUT/$step.done" ] && { log "skip $step"; return; }
  log "start $step: $*"
  "$@" > "$OUT/$step.log" 2>&1
  local rc=$?
  log "end $step rc=$rc"
  [ $rc -eq 0 ] && touch "$OUT/$step.done"
}
ab() {   # ab <step> <attr> <extra args...>
  local step=$1 attr=$2; shift 2
  run "$step" /home/ttuser/.coworker/scripts/benchlock.sh bzx-hostpath -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --repeat 4 \
    --ab-attr "$attr" --label "$step" --out "$OUT/$step.json" "$@"
}
ab hp1_normal tt_bio.tenstorrent:_HOST_CAST
ab hp1_fast   tt_bio.tenstorrent:_HOST_CAST --fast
log "chain done"
