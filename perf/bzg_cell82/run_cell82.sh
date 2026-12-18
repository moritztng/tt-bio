#!/bin/bash
# bzg-cell82 on Equinix Galaxy .33:
#   Phase 1: 16 paired ABBA legs (2 pairs x 8 chips) width-16 (diff_lanes) at 160 W,
#            pr82 (45c35a08a6) vs base (origin/main 287dc05c58).
#   Digest gate: stop and fail if any pr82 leg differs from DITSTEPPREC sp1000 digests.
#   Phase 2: 8-chip concurrent run of pr82 (width-16, 160 W) for the per-chip server number.
set -u

R=/home/ttuser/bzg/bzg-cell82
export PATH=/home/ttuser/bzg/env/bin:$PATH
TREE_PR82=$R/tree-pr82
TREE_BASE=$R/tree-base
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
PY=/home/ttuser/bzg/env/bin/python
CHIPS="${CHIPS:-18 19 20 21 22 23 25 27}"
DUR="${DUR:-300}"
STOP=$R/STOPPED

. "$TREE_PR82/perf/bzg_precision/pod_lib.sh"
CLAIM_N0=$(wc -l < "$CLAIM")
log() { echo "$(date -u +%FT%TZ) $*"; }
stopped() { [ -e "$STOP" ] && echo yes; }

chip_to_node() {
  case "$1" in
    18) echo 26 ;; 19) echo 27 ;; 20) echo 28 ;; 21) echo 29 ;;
    22) echo 30 ;; 23) echo 31 ;; 25) echo 17 ;; 27) echo 19 ;;
    *) echo "unknown chip $1" >&2; return 1 ;;
  esac
}

set_and_check_160w() {
  local chip=$1 node out try
  node=$(chip_to_node "$chip") || return 1
  for try in 1 2 3; do
    "$TDP" "$node" set 160 >/dev/null 2>&1 || true
    out=$("$TDP" "$node" get 2>&1)
    if echo "$out" | grep -q "tdp_limit 160 W"; then
      echo "$out"
      return 0
    fi
    sleep 2
  done
  log "ERROR: chip $chip (node $node) tdp_limit not 160 W after 3 tries: $out"
  return 1
}

mkdir -p "$R/out" "$R/abba-w16" "$R/conc8-w16"

# CPU preflight: confirm tree-pr82 has dit_hifi2+dit_w8+dit_qkvf_h2 in BH_LEVERS_NORMAL and tree-base does not.
BASE_LV=$(PYTHONPATH="$TREE_BASE" $PY -c 'import tt_bio.boltz2 as b; print(",".join(sorted(b.BH_LEVERS_NORMAL)))')
PR82_LV=$(PYTHONPATH="$TREE_PR82" $PY -c 'import tt_bio.boltz2 as b; print(",".join(sorted(b.BH_LEVERS_NORMAL)))')
PRE=$($PY -c "
base = set('$BASE_LV'.split(','))
pr82 = set('$PR82_LV'.split(','))
assert pr82 - base == {'dit_hifi2', 'dit_w8', 'dit_qkvf_h2'}, f'unexpected diff: +{pr82-base} -{base-pr82}'
assert base - pr82 == set(), f'unexpected removals: {base-pr82}'
assert {'diff_lanes', 'dit_qsplit', 'dit_sig_cons'}.issubset(base), 'missing main levers'
print(f'base={len(base)} pr82={len(pr82)} added={sorted(pr82-base)}')
") || { log "PREFLIGHT FAILED"; exit 2; }
log "preflight ok: $PRE"

cell() {  # cell <chip> <arm> <name> <tree> <outdir> <seed_cache>
  local c=$1 arm=$2 name=$3 tree=$4 outdir=$5 seed=$6
  local d="$outdir/c${c}-${arm}" node rc=1 try t0 t1
  node=$(chip_to_node "$c") || return 1
  mkdir -p "$d/out"
  [ -d "$d/metal-cache" ] || cp -a "$seed" "$d/metal-cache" 2>/dev/null || mkdir -p "$d/metal-cache"
  for try in 1 2; do
    [ -n "$(stopped)" ] && return 3
    env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$c" >> "$d/out/${name}.reset.log" 2>&1 || true
    sleep 2
    t0=$(set_and_check_160w "$c") || return 4
    echo "pre:  $(date -u +%FT%TZ) $t0" > "$d/out/${name}.tdp"
    env NO_RESET=1 BZG_DIR="$d" DURATION_S="$DUR" TIMING_LOCK_MODE=sh \
      timeout 2700 bash "$tree/perf/bzg_cell1/run.sh" "$name" "$c" --width 16 >> "$R/out/run.log" 2>&1
    rc=$?
    t1=$("$TDP" "$node" get 2>&1 || true)
    echo "post: $(date -u +%FT%TZ) $t1" >> "$d/out/${name}.tdp"
    [ $rc -eq 0 ] && break
    grep -q "active ethernet core" "$d/out/${name}.log" 2>/dev/null || break
    log "cell $name c$c try $try rc=$rc (eth core), retrying once"
    rm -f "$d/out/${name}.json"
  done
  log "cell $name c$c rc=$rc ($(echo "$t1" | tr '\n' ' '))"
  return $rc
}

timer_abba() {  # timer_abba <chip> <first_arm>
  local c=$1 p a ord=("pr82 base" "base pr82")
  [ "$2" = base ] && ord=("base pr82" "pr82 base")
  for p in 1 2; do
    for a in ${ord[p-1]}; do
      [ -n "$(stopped)" ] && return 3
      if [ "$a" = pr82 ]; then
        cell "$c" pr82 "pr82_w16_c${c}_p${p}" "$TREE_PR82" "$R/abba-w16" "$SEED_CACHE"
      else
        cell "$c" base "base_w16_c${c}_p${p}" "$TREE_BASE" "$R/abba-w16" "$SEED_CACHE"
      fi
    done
  done
}

guard() {
  while sleep 180; do
    why=$(foreign) && {
      log "STOP: $why"
      echo "$why" > "$STOP"
      pkill -INT -f "cell1[.]py.*--work-dir $R/"
      sleep 30
      pkill -KILL -f "cell1[.]py.*--work-dir $R/"
      return
    }
  done
}

rm -f "$STOP"
why=$(foreign) && { log "refused: $why"; exit 3; }
log "bzg-cell82 start chips=($CHIPS) dur=${DUR}s base=$(cat $TREE_BASE/.commit) pr82=$(cat $TREE_PR82/.commit)"
guard & G=$!

# Phase 1: Paired ABBA width-16 across all 8 chips (16 pairs)
log "=== PHASE 1: ABBA width-16 ==="
i=0
for c in $CHIPS; do
  i=$((i + 1)); [ $((i % 2)) = 1 ] && first=pr82 || first=base
  timer_abba "$c" "$first" > "$R/out/abba_c${c}.log" 2>&1 &
  sleep 2
done
wait $(jobs -p | grep -v "^$G$")

if [ -n "$(stopped)" ]; then
  kill "$G" 2>/dev/null
  log "STOPPED during Phase 1"
  exit 3
fi

$PY "$R/read_cell82.py" abba "$R/abba-w16" > "$R/abba-w16/summary.txt" 2>&1
RC_ABBA=$?
cat "$R/abba-w16/summary.txt"
if [ $RC_ABBA -ne 0 ]; then
  kill "$G" 2>/dev/null
  log "PHASE 1 GATE FAILED rc=$RC_ABBA (stopping before Phase 2)"
  exit $RC_ABBA
fi

# Phase 2: One 8-chip concurrent run of pr82 (width-16, 160 W)
log "=== PHASE 2: 8-CHIP CONCURRENT pr82 width-16 ==="
for c in $CHIPS; do
  seed="$R/abba-w16/c${c}-pr82/metal-cache"
  [ -d "$seed" ] || seed="$SEED_CACHE"
  cell "$c" pr82 "conc8_w16_c${c}" "$TREE_PR82" "$R/conc8-w16" "$seed" > "$R/out/conc8_c${c}.log" 2>&1 &
  sleep 1
done
wait $(jobs -p | grep -v "^$G$")

kill "$G" 2>/dev/null
if [ -n "$(stopped)" ]; then
  log "STOPPED during Phase 2"
  exit 3
fi

$PY "$R/read_cell82.py" conc8 "$R/conc8-w16" > "$R/conc8-w16/summary.txt" 2>&1
RC_CONC=$?
cat "$R/conc8-w16/summary.txt"
log "CELL82 DONE rc_conc=$RC_CONC"
exit $RC_CONC
