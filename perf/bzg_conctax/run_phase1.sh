#!/bin/bash
# bzg-conctax Phase 1 screen on Equinix Galaxy .33 (chips 18,19,20,21,22,23,25,27):
#   2 alternating 8-chip concurrent rounds across 5 host affinity/topology arms on origin/main:
#     Round 1: none -> corepair -> split_park -> ccd_spread -> none_park
#     Round 2: none_park -> ccd_spread -> split_park -> corepair -> none
#   Uses shared pod guard (pod_lib.sh), verifies 160 W TDP pre/post on our 8 chips only,
#   respects /tmp/bzg-timing.lock in shared mode (never collides with exclusive ABBA windows).
set -u

R=${R:-/home/ttuser/bzg/bzg-conctax}
TREE=${TREE:-$R/tt-bio}
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
PY=/home/ttuser/bzg/env/bin/python
CHIPS="${CHIPS:-18 19 20 21 22 23 25 27}"
DUR="${DUR:-120}"
WIDTH="${WIDTH:-16}"
PHASE="${PHASE:-p1}"
ARMS_R1="${ARMS_R1:-none corepair split_park ccd_spread none_park}"
ARMS_R2="${ARMS_R2:-none_park ccd_spread split_park corepair none}"
ROUNDS="${ROUNDS:-2}"
STOP=$R/STOPPED
OUT=$R/out/$PHASE

export PATH=/home/ttuser/bzg/env/bin:$PATH
. "$TREE/perf/bzg_precision/pod_lib.sh"
CLAIM_N0=$(wc -l < "$CLAIM")

mkdir -p "$OUT" "$R/mcache" "$R/work/$PHASE"
log() { echo "$(date -u +%FT%TZ) $*"; }
stopped() { [ -e "$STOP" ] && echo yes; }

chip_to_node() {
  case "$1" in
    18) echo 26 ;; 19) echo 27 ;; 20) echo 28 ;; 21) echo 29 ;;
    22) echo 30 ;; 23) echo 31 ;; 25) echo 17 ;; 27) echo 19 ;;
    *) echo "unknown chip $1" >&2; return 1 ;;
  esac
}

# Spread 8 chips across 7 distinct CCDs on .33 without overlapping hostgil (3,4,10,11) or census82 (0,1,2,6,7,13,15,29)
chip_to_spread_core() {
  case "$1" in
    18) echo 5  ;; # CCD 1 (4-7)
    19) echo 8  ;; # CCD 2 (8-11)
    20) echo 12 ;; # CCD 3 (12-15)
    21) echo 18 ;; # CCD 4 (16-19)
    22) echo 20 ;; # CCD 5 (20-23)
    23) echo 25 ;; # CCD 6 (24-27)
    25) echo 27 ;; # CCD 6 (24-27)
    27) echo 31 ;; # CCD 7 (28-31)
    *) echo "$1" ;;
  esac
}

ensure_160w() {
  local chip=$1 node out try
  node=$(chip_to_node "$chip") || return 1
  out=$("$TDP" "$node" get 2>&1 || true)
  if echo "$out" | grep -q "tdp_limit 160 W"; then
    echo "$out"
    return 0
  fi
  for try in 1 2 3; do
    "$TDP" "$node" set 160 >/dev/null 2>&1 || true
    out=$("$TDP" "$node" get 2>&1 || true)
    if echo "$out" | grep -q "tdp_limit 160 W"; then
      echo "$out"
      return 0
    fi
    sleep 2
  done
  log "ERROR: chip $chip (node $node) tdp_limit not 160 W: $out"
  return 1
}

guard() {
  while sleep 180; do
    why=$(foreign) && {
      log "STOP: $why"
      echo "$why" > "$STOP"
      pkill -INT -f "cell_conctax[.]py.*--work-dir $R/"
      sleep 25
      pkill -KILL -f "cell_conctax[.]py.*--work-dir $R/"
      return
    }
  done
}

run_one_chip() { # run_one_chip <chip> <arm> <round> <barrier_dir> <n_chips>
  local c=$1 arm=$2 rnd=$3 bdir=$4 nchips=$5
  local tag="${arm}_r${rnd}_c${c}"
  local jout="$OUT/${tag}.json"
  local lout="$OUT/${tag}.log"
  local tout="$OUT/${tag}.tdp"
  local wdir="$R/work/$PHASE/${tag}"
  local mc="$R/mcache/c${c}"
  local node t0 t1 rc=1 try core sib
  node=$(chip_to_node "$c") || return 1
  [ -d "$mc" ] || cp -a "$SEED_CACHE" "$mc" 2>/dev/null || mkdir -p "$mc"

  local thr=2
  local taskset_cmd=() extra_args=() extra_env=()
  case "$arm" in
    none)
      ;;
    none_park)
      extra_args+=(--park-threads)
      extra_env+=(OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0 NUMPY_MADVISE_HUGEPAGE=0)
      ;;
    corepair)
      taskset_cmd=(taskset -c "${c},$((c + 32))")
      ;;
    split_park)
      taskset_cmd=(taskset -c "${c},$((c + 32))")
      extra_args+=(--main-cpus "$c" --bg-cpus "$((c + 32))" --park-threads)
      extra_env+=(OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0 NUMPY_MADVISE_HUGEPAGE=0)
      ;;
    ccd_spread)
      core=$(chip_to_spread_core "$c")
      sib=$((core + 32))
      taskset_cmd=(taskset -c "${core},${sib}")
      extra_args+=(--main-cpus "$core" --bg-cpus "$sib" --park-threads)
      extra_env+=(OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0 NUMPY_MADVISE_HUGEPAGE=0)
      ;;
    ccd_pair)
      core=$(chip_to_spread_core "$c")
      sib=$((core + 32))
      taskset_cmd=(taskset -c "${core},${sib}")
      ;;
    corepair_t1)
      thr=1
      taskset_cmd=(taskset -c "${c},$((c + 32))")
      extra_args+=(--interop-threads 1)
      ;;
    ccd_pair_t1)
      thr=1
      core=$(chip_to_spread_core "$c")
      sib=$((core + 32))
      taskset_cmd=(taskset -c "${core},${sib}")
      extra_args+=(--interop-threads 1)
      ;;
    ccd_split_t1)
      thr=1
      core=$(chip_to_spread_core "$c")
      sib=$((core + 32))
      taskset_cmd=(taskset -c "${core},${sib}")
      extra_args+=(--main-cpus "$core" --bg-cpus "$sib" --interop-threads 1)
      ;;
    *)
      log "ERROR: unknown arm $arm"
      return 2
      ;;
  esac

  for try in 1 2; do
    [ -n "$(stopped)" ] && return 3
    if [ "$try" -eq 2 ]; then
      env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$c" >> "$lout" 2>&1 || true
      sleep 2
    fi
    t0=$(ensure_160w "$c") || return 4
    echo "pre:  $(date -u +%FT%TZ) $t0" > "$tout"
    env \
      TT_VISIBLE_DEVICES="$c" \
      TT_BIO_CACHE=/home/ttuser/bzg/cache \
      BOLTZ_CACHE=/home/ttuser/bzg/cache \
      TT_METAL_CACHE="$mc" \
      OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" OPENBLAS_NUM_THREADS="$thr" NUMEXPR_NUM_THREADS="$thr" \
      "${extra_env[@]}" \
      flock -w 600 "/tmp/bzg-chip-${c}.lock" \
      "${taskset_cmd[@]}" \
      timeout 1800 "$PY" -u "$TREE/perf/bzg_conctax/cell_conctax.py" \
        --arm "$arm" --width "$WIDTH" --warmup 2 --duration-s "$DUR" --threads "$thr" \
        --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh \
        --barrier-dir "$bdir" --barrier-n "$nchips" \
        --work-dir "$wdir" --out "$jout" "${extra_args[@]}" >> "$lout" 2>&1
    rc=$?
    t1=$("$TDP" "$node" get 2>&1 || true)
    echo "post: $(date -u +%FT%TZ) $t1" >> "$tout"
    [ $rc -eq 0 ] && break
    grep -q "active ethernet core" "$lout" 2>/dev/null || break
    log "retry $tag try=$try rc=$rc (eth core)"
    rm -f "$jout"
  done
  rm -rf "$wdir"
  log "done $tag rc=$rc"
  return $rc
}

run_round() { # run_round <arm> <round>
  local arm=$1 rnd=$2 c
  local nchips
  nchips=$(echo "$CHIPS" | wc -w)
  local bdir="$R/work/$PHASE/barrier_${arm}_r${rnd}"
  rm -rf "$bdir"
  mkdir -p "$bdir"
  log "=== CONC8 START arm=$arm round=$rnd chips=($CHIPS) dur=${DUR}s width=$WIDTH ==="
  local pids=()
  for c in $CHIPS; do
    run_one_chip "$c" "$arm" "$rnd" "$bdir" "$nchips" &
    pids+=($!)
    sleep 1
  done
  local fail=0 p
  for p in "${pids[@]}"; do
    wait "$p" || fail=$((fail + 1))
  done
  log "=== CONC8 END arm=$arm round=$rnd fail=$fail ==="
}

rm -f "$STOP" "$OUT/phase.done"
why=$(foreign) && { log "refused: $why"; exit 3; }
log "bzg-conctax $PHASE start commit=$(cat "$TREE/.commit" 2>/dev/null || echo ?) chips=($CHIPS) dur=${DUR}s"
guard & G=$!

# One initial TDP check across all 8 chips
for c in $CHIPS; do
  ensure_160w "$c" >/dev/null || { kill "$G" 2>/dev/null; exit 4; }
done

for rnd in $(seq 1 "$ROUNDS"); do
  if [ $((rnd % 2)) -eq 1 ]; then
    arms="$ARMS_R1"
  else
    arms="$ARMS_R2"
  fi
  for arm in $arms; do
    [ -n "$(stopped)" ] && break 2
    run_round "$arm" "$rnd"
  done
done

kill "$G" 2>/dev/null
if [ -n "$(stopped)" ]; then
  log "STOPPED by foreign guard"
  exit 3
fi

"$PY" "$TREE/perf/bzg_conctax/read_conctax.py" "$OUT" | tee "$OUT/summary.txt"
date -u +%FT%TZ > "$OUT/phase.done"
log "bzg-conctax $PHASE COMPLETE"
