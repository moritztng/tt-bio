#!/bin/bash
# Decisive B=8 price for ONE lever against the shipped normal set on Galaxy .33 (row bzg-dh2-grade).
#
#   CHIP=28 TAG=g1 LEV=+dit_cond_grid PAIRS=4 nohup bash perf/bzg_dh2/timing2.sh > $ROW/timing_g1.log 2>&1 &
#
# timing.sh ran one pair of legs per arm and the two legs straddled, so the sign never resolved. This runs
# PAIRS interleaved ABBA pairs (n0, test, test, n0, ...) inside a single hold of the campaign timing lock and
# prints the per-pair deltas, so a saving smaller than the leg-to-leg spread is still readable as a sign.
# AICLK is sampled by batch_bench during the timed rounds; a median under 1300 makes the leg an artifact.
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dh2-grade}; T=$ROW/tt-bio
PY=${PY:-/home/ttuser/bzg/env/bin/python}
CHIP=${CHIP:-28}; REP=${REP:-2}; PAIRS=${PAIRS:-4}; START=${START:-1}
TAG=${TAG:-g1}; LEV=${LEV:-+dit_cond_grid}
OUT=${OUT:-$ROW/timing4}; mkdir -p "$OUT"
cd "$T" || exit 1
. perf/bzg_precision/pod_lib.sh
# baseline the claim file, or every historical CLAIM line reads as a live intruder
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
load() { cut -d' ' -f1 /proc/loadavg; }

why=$(foreign) && { log "NOT LAUNCHING: $why"; echo "$why" > "$OUT/STOPPED"; exit 3; }
exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { log "chip $CHIP busy 2 h, giving up"; exit 4; }
log "chip $CHIP lock held"
# The campaign timing lock is taken PER PAIR, not for the whole run: a pair is two adjacent legs, which is
# what the comparison needs, and releasing between pairs keeps a queued leg from waiting an hour.
quiet() {
  local t0=$(date +%s)
  while awk -v l="$(load)" 'BEGIN{exit !(l>9.99)}'; do
    [ $(( $(date +%s) - t0 )) -lt ${LOAD_WAIT_S:-3600} ] || { log "load $(load) still loud, pair skipped"; return 5; }
    sleep 60
  done
}

RUN=$OUT PAT="bzg_batch/batch_bench.py" EVERY=120 setsid nohup bash perf/bzg_precision/pod_watch.sh \
  >> "$OUT/watch.log" 2>&1 &
WATCH=$!

leg() {  # leg <name> <levers>
  local name=$1 lev=$2
  why=$(foreign) && { log "STOP before $name: $why"; echo "$why" > "$OUT/STOPPED"; kill $WATCH 2>/dev/null; exit 3; }
  log "leg $name levers='$lev' load $(load)"
  taskset -c $CHIP,$((CHIP + 32)) env \
    TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-dh2-grade \
    TT_BIO_LEVERS="$lev" TT_METAL_CACHE=$OUT/mcache/c$CHIP \
    TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
    timeout ${TIMEOUT_S:-9000} "$PY" perf/bzg_batch/batch_bench.py --batch 8 --repeat $REP --trace \
      --out "$OUT/$name.json" >> "$OUT/$name.log" 2>&1
  log "leg $name rc=$? load $(load)"
}

for p in $(seq $START $PAIRS); do
  [ -s "$OUT/STOPPED" ] && { log "STOPPED: $(cat $OUT/STOPPED)"; break; }
  (
    exec 8> /tmp/bzg-timing.lock
    flock -w ${LOCK_WAIT_S:-10800} 8 || { log "pair $p: timing lock not granted"; exit 4; }
    quiet || exit 5
    log "TIMING LOCK taken for pair $p, load $(load)"
    if [ $((p % 2)) = 1 ]; then leg n0_$p ""; leg ${TAG}_$p "$LEV"
    else                        leg ${TAG}_$p "$LEV"; leg n0_$p ""; fi
    log "TIMING LOCK released after pair $p"
  )
done

kill $WATCH 2>/dev/null
log "legs done, per-pair deltas:"
$PY - "$OUT" "$TAG" "$PAIRS" <<'PYEOF'
import json, sys, statistics
out, tag, pairs = sys.argv[1], sys.argv[2], int(sys.argv[3])
def cell(path, B):
    d = json.load(open(path))
    for c in d["cells"]:
        if c["B"] == B:
            # aiclk is keyed by device id, so the median lives one level down (it read
            # "MISSING 'median'" on a run whose legs were both on disk)
            return c["s_per_fold"], min(v["median"] for v in c["aiclk"].values())
    raise KeyError(f"{path}: no B={B}")
for B in (8, 1):
    ds = []
    for p in range(1, pairs + 1):
        try:
            a, ca = cell(f"{out}/n0_{p}.json", B); b, cb = cell(f"{out}/{tag}_{p}.json", B)
        except Exception as e:
            print(f"B={B} pair {p}: MISSING {e}"); continue
        ds.append(b - a)
        print(f"B={B} pair {p}: n0 {a:.3f} (aiclk {ca}) {tag} {b:.3f} (aiclk {cb}) delta {b-a:+.3f}")
    if ds:
        print(f"B={B} mean delta {statistics.mean(ds):+.4f} s/fold over {len(ds)} pairs; "
              f"{sum(d<0 for d in ds)} pairs faster / {sum(d>0 for d in ds)} slower")
PYEOF
log "timing2 done"
