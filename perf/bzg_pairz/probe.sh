#!/bin/bash
# bzg-pair-bfp8: one probe on one Galaxy .33 chip, under the campaign's locks and watch.
#   nohup bash perf/bzg_pairz/probe.sh <chip> <tag> [--timing] <script.py> [args] >> $ROW/probe.log 2>&1 &
# A literal OUT argument becomes $ROW/out/<tag>.jsonl. Holds the chip lock for the whole run. Byte probes and
# per-op microbenchmarks run without the host-wide timing lock (state/bzg/TIMING-QUEUE.md: only seconds-per-fold
# legs take it); --timing takes it for a fold leg. Either way the script records loadavg and AICLK with its numbers.
# Campaign reset rule: a chip is reset only when its sysfs tt_heartbeat reads 4294967295, one at a time under
# /tmp/bzg-reset.lock, then polled until the heartbeat climbs. A live chip is never reset.
set -u
CHIP=$1; TAG=$2; shift 2
LOCK=""; [ "${1:-}" = --timing ] && { LOCK="flock -w 10800 /tmp/bzg-timing.lock"; shift; }
SCRIPT=$1; shift
CORES=$CHIP,$((CHIP + 32))
ROW=/home/ttuser/bzg/bzg-pair-bfp8; T=${T:-$ROW/tt-bio}   # T=<tree> probes a second checkout while a grade imports the first
OUT=$ROW/out/$TAG.jsonl
ARGS=(); for a in "$@"; do [ "$a" = OUT ] && ARGS+=("$OUT") || ARGS+=("$a"); done
mkdir -p $ROW/out $ROW/mcache
say() { echo "$(date -u +%FT%TZ) $TAG: $* load=$(cut -d' ' -f1 /proc/loadavg)"; }

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { say "chip $CHIP busy for 2 h, giving up"; exit 4; }

HB=/sys/class/tenstorrent/tenstorrent!$CHIP/tt_heartbeat
hb() { cat "$HB" 2>/dev/null || echo missing; }
if [ "$(hb)" = 4294967295 ]; then
  say "chip $CHIP heartbeat 4294967295, resetting"
  flock /tmp/bzg-reset.lock env PATH=/home/ttuser/bzg/env/bin:$PATH \
    timeout 300 tt-smi -r $CHIP >> $ROW/out/${TAG}_reset.log 2>&1
  h0=$(hb); for _ in $(seq 12); do sleep 5; h1=$(hb); [ "$h1" != 4294967295 ] && [ "$h1" != "$h0" ] && break; done
  say "chip $CHIP heartbeat after reset $h0 -> $h1"
  [ "$h1" = 4294967295 ] && { say "chip $CHIP did not come back, leaving it"; exit 5; }
fi

cd $T
$LOCK bash -c "
  set -u
  echo \"\$(date -u +%FT%TZ) $TAG running on chip $CHIP (${LOCK:+timing lock held, }heartbeat \$(cat '$HB'), load=\$(cut -d' ' -f1 /proc/loadavg))\"
  RUN=$ROW PAT='$OUT' EVERY=60 bash perf/bzg_precision/pod_watch.sh >> $ROW/watch.log 2>&1 &
  watch=\$!
  trap 'kill \$watch 2>/dev/null' EXIT
  env TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-pair-bfp8 \
      TT_METAL_CACHE=$ROW/mcache/c$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
    timeout 3600 taskset -c $CORES /home/ttuser/bzg/env/bin/python $SCRIPT ${ARGS[*]} >> $ROW/out/$TAG.log 2>&1"
rc=$?
say "rc=$rc"
exit $rc
