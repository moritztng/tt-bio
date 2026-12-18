#!/bin/bash
# bzg-conctax Phase 2b diagnostic on Equinix Galaxy .33 (chips 18,19,20,21,22,23,25,27):
#   2 mirrored rounds x 4 arms x 8 chips x 120 s steady on shipped cell1.py (--width 16,
#   --threads 2, default --host-mode process, 160 W TDP) comparing:
#     - corepair   : 1 physical core / 2 SMT threads per chip (origin/main run.sh baseline)
#     - none       : unpinned across all 64 CPUs
#     - ccd_domain : 1 dedicated 4-core / 8-thread L3 CCD domain per chip (CCD 0..7)
#     - ccd_dense  : 4 chips sharing 1 4-core / 8-thread L3 CCD (32-chip Galaxy density: CCD4 & CCD5)
set -u

R=${R:-/home/ttuser/bzg/bzg-conctax}
TREE=${TREE:-$R/tt-bio}
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
PY=/home/ttuser/bzg/env/bin/python
CHIPS="${CHIPS:-18 19 20 21 22 23 25 27}"
DUR="${DUR:-120}"
WIDTH="${WIDTH:-16}"
PHASE="${PHASE:-p2b}"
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

chip_to_ccd_domain() {
  case "$1" in
    18) echo "0-3,32-35"   ;; # CCD 0
    19) echo "4-7,36-39"   ;; # CCD 1
    20) echo "8-11,40-43"  ;; # CCD 2
    21) echo "12-15,44-47" ;; # CCD 3
    22) echo "16-19,48-51" ;; # CCD 4
    23) echo "20-23,52-55" ;; # CCD 5
    25) echo "24-27,56-59" ;; # CCD 6
    27) echo "28-31,60-63" ;; # CCD 7
    *) echo "unknown chip $1" >&2; return 1 ;;
  esac
}

chip_to_ccd_dense() {
  case "$1" in
    18|19|20|21) echo "16-19,48-51" ;; # 4 chips on CCD 4 (32-chip density)
    22|23|25|27) echo "20-23,52-55" ;; # 4 chips on CCD 5 (32-chip density)
    *) echo "unknown chip $1" >&2; return 1 ;;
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
      pkill -INT -f "cell1[.]py.*--work-dir $R/"
      sleep 25
      pkill -KILL -f "cell1[.]py.*--work-dir $R/"
      return
    }
  done
}

run_one_chip() {
  local c=$1 arm=$2 rnd=$3 bdir=$4 nchips=$5
  local tag="${arm}_r${rnd}_c${c}"
  local jout="$OUT/${tag}.json"
  local lout="$OUT/${tag}.log"
  local tout="$OUT/${tag}.tdp"
  local wdir="$R/work/$PHASE/${tag}"
  local mc="$R/mcache/c${c}"
  local node t0 t1 rc=1 try mask
  node=$(chip_to_node "$c") || return 1
  [ -d "$mc" ] || cp -a "$SEED_CACHE" "$mc" 2>/dev/null || mkdir -p "$mc"

  local taskset_cmd=() aff_mode="none"
  case "$arm" in
    corepair)
      aff_mode="corepair"
      ;;
    none)
      aff_mode="none"
      ;;
    ccd_domain)
      mask=$(chip_to_ccd_domain "$c") || return 2
      taskset_cmd=(taskset -c "$mask")
      aff_mode="none"
      ;;
    ccd_dense)
      mask=$(chip_to_ccd_dense "$c") || return 2
      taskset_cmd=(taskset -c "$mask")
      aff_mode="none"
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
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
      flock -w 600 "/tmp/bzg-chip-${c}.lock" \
      "${taskset_cmd[@]}" \
      timeout 1800 "$PY" -u "$TREE/perf/bzg_cell1/cell1.py" \
        --width "$WIDTH" --warmup 2 --duration-s "$DUR" --threads 2 \
        --cpu-affinity "$aff_mode" \
        --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh \
        --barrier-dir "$bdir" --barrier-n "$nchips" \
        --work-dir "$wdir" --out "$jout" >> "$lout" 2>&1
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

run_round() {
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

for c in $CHIPS; do
  ensure_160w "$c" >/dev/null || { kill "$G" 2>/dev/null; exit 4; }
done

for rnd in $(seq 1 "$ROUNDS"); do
  if [ "$((rnd % 2))" -eq 1 ]; then
    arms="corepair none ccd_domain ccd_dense"
  else
    arms="ccd_dense ccd_domain none corepair"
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
