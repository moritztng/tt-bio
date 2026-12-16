#!/bin/bash
# 44-fold Boltz-2 accuracy grade on Galaxy .33, fanned over this row's chips. Same protocol as
# perf/bzx_precision/grade_run.sh (11 ground-truth complexes x seeds 101 cold + 102-104 warm, l512 as the no-truth
# control, 5 samples, shipped trace default), but every arm runs at once: each arm gets len(CHIPS)/len(ARMS) chips
# and its inputs are dealt to them longest first. bench.py writes RUN/<arm>/c<chip>/bench.jsonl and grade.py rglobs
# those, so a sharded arm grades exactly like a one-card arm (perf/spd/grade.py RUN --base n0 --test <arm>).
#
# Card independence is checked for free: arm `x0` folds the first n0 input again on a different chip; its coords
# digests must equal n0's (an output that depends on the card is a hard stop, not a precision cost).
#
# Pod watch (charter state/bzg/CHARTER.md): before launch and every WATCH_S while running, a foreign process on any
# /dev/tenstorrent node, an interactive login, or a new claim line naming .33 kills every arm and writes RUN/STOPPED.
#
#   ROW=/home/ttuser/bzg/bzg-precision-graded CHIPS="20 21 22 23 24 25 26 27" \
#   ARMS="n0 s14b8:L=+trimul_t1b8" RUN=$ROW/run1 nohup bash grade_glx.sh > $ROW/run1.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-precision-graded}
TREE=${TREE:-$ROW/tt-bio}
PY=${PY:-/home/ttuser/bzg/env/bin/python}
DATA=${DATA:-$ROW/spd-data}
RUN=${RUN:?RUN=<run dir>}
CHIPS=(${CHIPS:-20 21 22 23 24 25 26 27})
ARMS=(${ARMS:-n0})
IN=${IN:-9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512}
WATCH_S=${WATCH_S:-600}
HOLDER=${HOLDER:-worker:bzg-precision-graded}   # TT_BIO_LEASE_HOLDER of every fold
# Weights and MSA cache are census's (READY); the kernel cache is per chip, so 8 concurrent JIT builds never
# write the same cache entry. Seeded from census's warm cache so only this run's new kernels compile.
export TT_BIO_CACHE=${TT_BIO_CACHE:-/home/ttuser/bzg/cache} BOLTZ_CACHE=${BOLTZ_CACHE:-/home/ttuser/bzg/cache}
SEED_CACHE=${SEED_CACHE:-/home/ttuser/bzg/census/metal-cache}
EXTRA=${EXTRA:-}            # extra bench.py flags, e.g. "--samples 1 --recycles 3" for the fair-protocol timing
LIB=$(cd "$(dirname "$0")" && pwd)/pod_lib.sh     # resolved before the cd, $0 may be relative
mkdir -p "$RUN"; cd "$TREE" || exit 1
. "$LIB"
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }

why=$(foreign) && { log "NOT LAUNCHING: $why"; echo "$why" > $RUN/STOPPED; exit 3; }

# deal: arm i gets chips [i*per, (i+1)*per); inputs longest first, each to the least-loaded chip of its arm
per=$(( ${#CHIPS[@]} / ${#ARMS[@]} )); [ $per -ge 1 ] || { log "more arms (${#ARMS[@]}) than chips"; exit 2; }
plan=$("$PY" - "$DATA" "$IN" "$per" <<'EOF'
import sys, yaml, pathlib
data, names, per = pathlib.Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3])
size = {}
for n in names:
    y = yaml.safe_load((data / "inputs" / f"{n}.yaml").read_text())
    size[n] = sum(len(next(iter(s.values())).get("sequence", "") or "") or 1 for s in y["sequences"])
load, shard = [0] * per, [[] for _ in range(per)]
for n in sorted(names, key=lambda n: -size[n] ** 2):   # pair work grows ~N^2..N^3
    k = load.index(min(load)); shard[k].append(n); load[k] += size[n] ** 2
print(" ".join(",".join(s) for s in shard))
EOF
) || { log "planning failed"; exit 2; }
SHARDS=($plan); log "per-arm shards: ${SHARDS[*]}"

PIDS=()
for i in "${!ARMS[@]}"; do
  arm=${ARMS[$i]}; name=${arm%%:*}
  for k in $(seq 0 $((per - 1))); do
    chip=${CHIPS[$((i * per + k))]}; ins=${SHARDS[$k]}; out=$RUN/$name/c$chip
    [ -n "$ins" ] || continue
    [ -s $out/done ] && continue
    pgrep -f "bench.py .*--out $out " > /dev/null && { log "skip $name c$chip: already running"; continue; }
    mkdir -p $out
    [ -d $RUN/mcache/c$chip ] || { mkdir -p $RUN/mcache; cp -a $SEED_CACHE $RUN/mcache/c$chip 2>/dev/null || mkdir -p $RUN/mcache/c$chip; }
    # A shard retries: a Galaxy chip whose ethernet cores were left active throws at open
    # ("Timed out while waiting for active ethernet core"), which `tt-smi -r <chip>` clears. The partial
    # bench.jsonl of a failed attempt is archived so no rep is graded twice.
    ( for try in 1 2 3; do
        # the chip lock every BZG row takes (state/bzg/CHARTER.md): a chip shared with another row waits its turn
        flock /tmp/bzg-chip-$chip.lock env PYTHONPATH=$TREE TT_METAL_CACHE=$RUN/mcache/c$chip TT_VISIBLE_DEVICES=$chip \
          TT_BIO_LEASE_CARDS=$chip TT_BIO_LEASE_HOLDER=$HOLDER \
          timeout 14400 "$PY" perf/spd/bench.py --model boltz2 --data $DATA --out $out --chip $chip --arm "$arm" \
            --inputs $ins --seed 101 --warm 3 $EXTRA > $out/bench.log.$try 2>&1 \
          && { date -u +%FT%TZ > $out/done; break; }
        log "retry $name c$chip after attempt $try"
        [ -s $out/bench.jsonl ] && mv $out/bench.jsonl $out/bench.jsonl.try$try
        # campaign reset rule: only a chip whose heartbeat reads 4294967295, one at a time under the shared lock
        [ "$(cat "/sys/class/tenstorrent/tenstorrent!$chip/tt_heartbeat" 2>/dev/null)" = 4294967295 ] &&
          flock /tmp/bzg-reset.lock \
            env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $chip >> $out/reset.log 2>&1
        sleep $((60 * try))
      done; log "end $name c$chip done=$([ -s $out/done ] && echo 1 || echo 0)" ) &
    PIDS+=($!); log "start $name c$chip pid $! inputs $ins"
  done
done
# card-independence probe: first input of n0's first shard, again, on the last chip of the last arm
if [ "${XCHECK:-1}" = 1 ] && [ "${ARMS[0]%%:*}" = n0 ] && [ ${#ARMS[@]} -gt 1 ]; then
  x_in=${SHARDS[0]%%,*}; x_chip=${CHIPS[$(( ${#ARMS[@]} * per - 1 ))]}
  log "x0 queued: $x_in on c$x_chip after that chip's arm"
fi

while :; do
  alive=0; for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  sleep $WATCH_S &
  wait $!
  if why=$(foreign); then
    log "STOP: $why"; echo "$why" > $RUN/STOPPED
    pkill -INT -f "perf/spd/bench.py.*--out $RUN/" ; sleep 30; pkill -KILL -f "perf/spd/bench.py.*--out $RUN/"
    exit 3
  fi
  log "watch ok"
done
if [ -n "${x_in:-}" ] && ! foreign >/dev/null; then
  out=$RUN/x0/c$x_chip; mkdir -p $out
  flock /tmp/bzg-chip-$x_chip.lock env PYTHONPATH=$TREE TT_METAL_CACHE=$RUN/mcache/c$x_chip TT_VISIBLE_DEVICES=$x_chip \
    TT_BIO_LEASE_CARDS=$x_chip TT_BIO_LEASE_HOLDER=$HOLDER \
    timeout 3600 "$PY" perf/spd/bench.py --model boltz2 --data $DATA --out $out --chip $x_chip --arm "x0" \
      --inputs $x_in --seed 101 --warm 1 $EXTRA > $out/bench.log 2>&1 && date -u +%FT%TZ > $out/done
  log "x0 rc=$?"
fi
log "all arms finished"
