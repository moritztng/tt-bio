#!/bin/bash
# bzg-final end-to-end supervisor on Equinix Galaxy .33 (160 W):
#   Phase 0: card-free unit tests + lever-set preflight (final == main, 62 BH normal levers)
#   Phase 1: 22-complex bit-exactness proof (11-set + cropped-512, final vs main on same chip)
#            + B=8 real-MSA cropped-512 digest proof (cond_l1 fused sigmoid + Boltz2HostProcess).
#            GATE: stops with rc=5 on any digest mismatch (requires 88-fold grade before timing).
#   Phase 2a: width-16 160 W paired ABBA (2 pairs/chip, mirrored start, 300 s steady, AICLK sampled)
#             final (main + census82 + hostgil) vs main (43fb89690f).
#             GATE: stops with rc=5 on any digest mismatch.
#   Phase 2b: width-16 160 W all-chips concurrent server cell (300 s steady, AICLK sampled).
set -u

R=/home/ttuser/bzg/bzg-final
export PATH=/home/ttuser/bzg/env/bin:$PATH
TREE_FINAL=$R/tree-final
TREE_MAIN=$R/tree-main
DATA=/home/ttuser/bzg/bzg-main-grade/spd-data
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
G=/home/ttuser/bzg/census/guard.sh
PY=/home/ttuser/bzg/env/bin/python
CHIPS="${CHIPS:-7 13 14 16 17 28 30}"
DUR="${DUR:-300}"
STOP=$R/STOPPED
SKIP_PHASE1="${SKIP_PHASE1:-0}"
SKIP_ABBA="${SKIP_ABBA:-0}"

log() { echo "$(date -u +%FT%TZ) $*"; }
stopped() { [ -e "$STOP" ] && echo yes; }

chip_to_node() {
  local c=$1
  if [ "$c" -le 15 ]; then echo "$c"
  elif [ "$c" -le 23 ]; then echo $((c + 8))
  else echo $((c - 8))
  fi
}

check_guard() {
  local g
  g=$(bash "$G") || { echo "$g"; return 1; }
  return 0
}

set_and_check_160w() {
  local chip=$1 node out telem try
  node=$(chip_to_node "$chip") || return 1
  for try in 1 2 3; do
    out=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$node" set 160 2>&1 | tail -1) || true
    telem=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$node" telem 2>&1 | tail -1) || true
    if echo "$telem" | grep -q "tdp_limit 160 "; then
      echo "$telem"
      return 0
    fi
    sleep 2
  done
  log "ERROR: chip $chip (node $node) tdp_limit not 160 W: $telem"
  return 1
}

read_telem() {
  local chip=$1 node
  node=$(chip_to_node "$chip")
  flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$node" telem 2>&1 | tail -1 || true
}

guard_loop() {
  while sleep 60; do
    [ -e "$R/final.done" ] && return 0
    local why
    if ! why=$(check_guard); then
      log "STOP (FOREIGN): $why"
      echo "$(date -u +%FT%TZ) $why" > "$STOP"
      pkill -INT -f "bzg-final" 2>/dev/null || true
      sleep 20
      pkill -KILL -f "cell1[.]py.*$R" 2>/dev/null || true
      pkill -KILL -f "bench[.]py.*$R" 2>/dev/null || true
      pkill -KILL -f "b8_digest[.]py.*$R" 2>/dev/null || true
      return 1
    fi
  done
}

mkdir -p "$R/out" "$R/digest" "$R/abba-w16" "$R/conc-w16" "$R/mcache"
rm -f "$STOP" "$R/final.done" "$R/STEP1_DIGEST_DIFF"

if ! why=$(check_guard); then
  log "REFUSED: $why"
  exit 3
fi

log "bzg-final start chips=($CHIPS) dur=${DUR}s final=$(cat "$TREE_FINAL/.commit") main=$(cat "$TREE_MAIN/.commit")"

# Phase 0: Lever preflight + card-free unit tests (including ttnn-dependent tests)
PRE=$($PY - <<PYEOF
import sys
def get_lv(p):
    sys.path.insert(0, p)
    for k in list(sys.modules):
        if k == "tt_bio" or k.startswith("tt_bio."):
            del sys.modules[k]
    import tt_bio.boltz2 as b
    s = set(b.BH_LEVERS_NORMAL)
    sys.path.pop(0)
    return s
lv_f = get_lv("$TREE_FINAL")
lv_m = get_lv("$TREE_MAIN")
assert lv_f == lv_m, f"lever mismatch: +{lv_f-lv_m} -{lv_m-lv_f}"
assert len(lv_f) == 62, f"expected 62 levers, got {len(lv_f)}"
assert {"triatt_lofi_sn", "dit_hifi2", "dit_w8", "dit_qkvf_h2", "diff_lanes"}.issubset(lv_f)
assert "dit_sparse_a2t" not in lv_f and "trimul_gin_hifi2_sn" not in lv_f
print(f"levers_ok={len(lv_f)} exact_match=True")
PYEOF
) || { log "PREFLIGHT FAILED"; exit 2; }
log "preflight: $PRE"

(cd "$TREE_FINAL" && env OMP_NUM_THREADS=4 PYTHONPATH="$TREE_FINAL" \
  "$PY" - <<PYEOF > "$R/out/preflight_tests.log" 2>&1
import tt_bio.tenstorrent as T
import tt_bio.hostproc as HP
from tt_bio.data.write import _FastModelDumper
assert T.FAST_LEVERS <= frozenset(T.LEVERS) and "triatt_b8" not in T.FAST_LEVERS
assert not T.UNGRADED_LEVERS & (T.FAST_LEVERS | T.NORMAL_LEVERS)
assert hasattr(HP, "Boltz2HostProcess")
assert _FastModelDumper is not None
print("preflight_ttnn_imports_ok")
PYEOF
) || { log "PREFLIGHT IMPORTS FAILED:"; cat "$R/out/preflight_tests.log"; exit 2; }
log "preflight imports ok: $(tail -1 "$R/out/preflight_tests.log")"

# Verify 160 W on all target chips before launching
for c in $CHIPS; do
  t=$(set_and_check_160w "$c") || exit 4
  log "pre-160w c$c: $t"
done

guard_loop &
GPID=$!
trap 'kill "$GPID" 2>/dev/null || true' EXIT

# ==============================================================================
# Phase 1: 22-complex bit-exactness proof (11-set + cropped-512) + B=8 real-MSA
# ==============================================================================
run_bench_arm() {
  local c=$1 arm=$2 tree=$3 inputs=$4 try rc=1
  local out="$R/digest/$arm/c$c"
  mkdir -p "$out" "$R/mcache/c${c}-${arm}"
  [ -d "$R/mcache/c${c}-${arm}/tt-metal" ] || cp -a "$SEED_CACHE/." "$R/mcache/c${c}-${arm}/" 2>/dev/null || true
  for try in 1 2 3; do
    [ -n "$(stopped)" ] && return 3
    ( cd "$tree" && env PYTHONPATH="$tree" \
      TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
      TT_METAL_CACHE="$R/mcache/c${c}-${arm}" TT_VISIBLE_DEVICES="$c" \
      TT_BIO_LEASE_CARDS="$c" TT_BIO_LEASE_HOLDER=worker:bzg-final \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      flock -w 600 "/tmp/bzg-chip-${c}.lock" \
      taskset -c "${c},$((c + 32))" \
      timeout 3600 "$PY" perf/spd/bench.py --model boltz2 --data "$DATA" \
      --out "$out" --chip "$c" --arm "$arm" --inputs "$inputs" --warm 0 --seed 101 \
      > "$out/bench.log.$try" 2>&1 )
    rc=$?
    [ $rc -eq 0 ] && { find "$out" -name 'coords_*.pt' -delete 2>/dev/null || true; return 0; }
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    if grep -q "active ethernet core" "$out/bench.log.$try" 2>/dev/null; then
      env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$c" >> "$out/reset.log" 2>&1 || true
      sleep 2
      set_and_check_160w "$c" >/dev/null 2>&1 || true
    fi
    sleep $((15 * try))
  done
  return $rc
}

run_b8_pair() {
  local c=$1 d="$R/digest/b8_9TH6_512" rc1 rc2
  mkdir -p "$d"
  ( cd "$TREE_FINAL" && env PYTHONPATH="$TREE_FINAL" \
    TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    TT_METAL_CACHE="$R/mcache/c${c}-final" TT_VISIBLE_DEVICES="$c" \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    flock -w 600 "/tmp/bzg-chip-${c}.lock" taskset -c "${c},$((c + 32))" \
    timeout 1800 "$PY" "$TREE_FINAL/perf/bzg_final/b8_digest.py" \
      --repo "$TREE_FINAL" --data "$DATA" --target 9TH6_512 --width 8 --host-mode process \
      --work-dir "$d/work_final" --out "$d/final.json" > "$d/final.log" 2>&1 )
  rc1=$?
  ( cd "$TREE_MAIN" && env PYTHONPATH="$TREE_MAIN" \
    TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    TT_METAL_CACHE="$R/mcache/c${c}-main" TT_VISIBLE_DEVICES="$c" \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    flock -w 600 "/tmp/bzg-chip-${c}.lock" taskset -c "${c},$((c + 32))" \
    timeout 1800 "$PY" "$TREE_FINAL/perf/bzg_final/b8_digest.py" \
      --repo "$TREE_MAIN" --data "$DATA" --target 9TH6_512 --width 8 --host-mode thread \
      --work-dir "$d/work_main" --out "$d/main.json" > "$d/main.log" 2>&1 )
  rc2=$?
  rm -rf "$d/work_final" "$d/work_main"
  [ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] || return 1
  "$PY" - <<PYEOF
import json, pathlib
a = json.loads(pathlib.Path("$d/final.json").read_text())
b = json.loads(pathlib.Path("$d/main.json").read_text())
s = {
    "target": a["target"], "width": a["width"],
    "bit_exact": (a["cifs"] == b["cifs"] and a["plddts"] == b["plddts"]),
    "final_cifs": a["cifs"], "main_cifs": b["cifs"],
    "addcmul_at_stats": a["addcmul_at_stats"], "mm_gres_stats": a["mm_gres_stats"],
}
pathlib.Path("$d/summary.json").write_text(json.dumps(s, indent=1) + "\n")
PYEOF
}

if [ "$SKIP_PHASE1" != "1" ]; then
  log "=== PHASE 1: 22-complex (11-set + cropped-512) + B=8 real-MSA bit-exactness ==="
  declare -A CHIP_INP=(
    [7]="9TH6,9TH6_512,9W8A,9W8A_512"
    [13]="9W3L,9W3L_512,9LLG,9LLG_512"
    [14]="9HL2,9HL2_512,9PCQ"
    [16]="9PCQ_512,9W89,9W89_512"
    [17]="9TY2,9TY2_512,9LV4"
    [28]="9LV4_512,28VJ,28VJ_512"
    [30]="9DBP,9DBP_512"
  )
  P1_PIDS=()
  for c in 7 13 14 16 17 28 30; do
    inps="${CHIP_INP[$c]}"
    (
      run_bench_arm "$c" final "$TREE_FINAL" "$inps"
      rc_f=$?
      run_bench_arm "$c" main "$TREE_MAIN" "$inps"
      rc_m=$?
      rc_b8=0
      if [ "$c" = "30" ] && [ $rc_f -eq 0 ] && [ $rc_m -eq 0 ]; then
        run_b8_pair "$c"
        rc_b8=$?
      fi
      log "phase1 c$c rc_final=$rc_f rc_main=$rc_m rc_b8=$rc_b8"
      exit $(( rc_f != 0 || rc_m != 0 || rc_b8 != 0 ))
    ) > "$R/out/p1_c${c}.log" 2>&1 &
    P1_PIDS+=($!)
    sleep 1
  done
  for pid in "${P1_PIDS[@]}"; do wait "$pid" || true; done

  [ -n "$(stopped)" ] && { log "STOPPED during Phase 1"; exit 3; }

  "$PY" "$TREE_FINAL/perf/bzg_final/read_final.py" digest "$R/digest" > "$R/digest/summary.txt" 2>&1
  RC_DIG=$?
  cat "$R/digest/summary.txt"
  if [ $RC_DIG -ne 0 ]; then
    echo "rc=$RC_DIG" > "$R/STEP1_DIGEST_DIFF"
    log "PHASE 1 DIGEST CHECK FAILED rc=$RC_DIG — stopping for full 88-fold grade!"
    exit $RC_DIG
  fi
  log "PHASE 1 BIT-EXACTNESS PASSED (22/22 + B=8 real-MSA)"
fi

# ==============================================================================
# Helper for Phase 2a (ABBA) & Phase 2b (Concurrent Server Cell)
# ==============================================================================
cell() {  # cell <chip> <arm> <name> <tree> <outdir> <seed_cache>
  local c=$1 arm=$2 name=$3 tree=$4 outdir=$5 seed=$6
  local d="$outdir/c${c}-${arm}" rc=1 try nr=1 t0 t1
  mkdir -p "$d/out"
  [ -d "$d/metal-cache" ] || cp -a "$seed" "$d/metal-cache" 2>/dev/null || mkdir -p "$d/metal-cache"
  for try in 1 2; do
    [ -n "$(stopped)" ] && return 3
    if [ "$nr" = "0" ]; then
      env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$c" >> "$d/out/${name}.reset.log" 2>&1 || true
      sleep 2
    fi
    t0=$(set_and_check_160w "$c") || return 4
    echo "pre:  $(date -u +%FT%TZ) $t0" > "$d/out/${name}.tdp"
    env NO_RESET=1 BZG_DIR="$d" DURATION_S="$DUR" TIMING_LOCK_MODE=sh \
      timeout 2700 bash "$tree/perf/bzg_cell1/run.sh" "$name" "$c" --width 16 >> "$R/out/run.log" 2>&1
    rc=$?
    t1=$(read_telem "$c")
    echo "post: $(date -u +%FT%TZ) $t1" >> "$d/out/${name}.tdp"
    [ $rc -eq 0 ] && break
    grep -q "active ethernet core" "$d/out/${name}.log" 2>/dev/null || break
    log "cell $name c$c try $try rc=$rc (eth core), retrying with reset"
    rm -f "$d/out/${name}.json"
    nr=0
  done
  log "cell $name c$c rc=$rc ($t1)"
  return $rc
}

timer_abba() {
  local c=$1 first=$2 p a ord=("final main" "main final")
  [ "$first" = "main" ] && ord=("main final" "final main")
  for p in 1 2; do
    for a in ${ord[p-1]}; do
      [ -n "$(stopped)" ] && return 3
      if [ "$a" = "final" ]; then
        local seed="$R/mcache/c${c}-final"
        [ -d "$seed" ] || seed="$SEED_CACHE"
        cell "$c" final "final_w16_c${c}_p${p}" "$TREE_FINAL" "$R/abba-w16" "$seed"
      else
        local seed="$R/mcache/c${c}-main"
        [ -d "$seed" ] || seed="$SEED_CACHE"
        cell "$c" main "main_w16_c${c}_p${p}" "$TREE_MAIN" "$R/abba-w16" "$seed"
      fi
    done
  done
}

if [ "$SKIP_ABBA" != "1" ]; then
  log "=== PHASE 2a: Paired ABBA width-16 (160 W, ${DUR}s steady, chips=$CHIPS) ==="
  P2A_PIDS=()
  i=0
  for c in $CHIPS; do
    i=$((i + 1))
    [ $((i % 2)) = 1 ] && first=final || first=main
    timer_abba "$c" "$first" > "$R/out/abba_c${c}.log" 2>&1 &
    P2A_PIDS+=($!)
    sleep 2
  done
  for pid in "${P2A_PIDS[@]}"; do wait "$pid" || true; done

  [ -n "$(stopped)" ] && { log "STOPPED during Phase 2a"; exit 3; }

  "$PY" "$TREE_FINAL/perf/bzg_final/read_final.py" abba "$R/abba-w16" > "$R/abba-w16/summary.txt" 2>&1
  RC_ABBA=$?
  cat "$R/abba-w16/summary.txt"
  if [ $RC_ABBA -ne 0 ]; then
    log "PHASE 2a ABBA GATE FAILED rc=$RC_ABBA"
    exit $RC_ABBA
  fi
fi

# ==============================================================================
# Phase 2b: All-chips Concurrent Server Cell (width-16, 160 W, 300 s steady)
# ==============================================================================
log "=== PHASE 2b: Concurrent Server Cell width-16 (160 W, ${DUR}s steady, chips=$CHIPS) ==="
P2B_PIDS=()
for c in $CHIPS; do
  seed="$R/abba-w16/c${c}-final/metal-cache"
  [ -d "$seed" ] || seed="$SEED_CACHE"
  cell "$c" final "conc_w16_c${c}" "$TREE_FINAL" "$R/conc-w16" "$seed" > "$R/out/conc_c${c}.log" 2>&1 &
  P2B_PIDS+=($!)
  sleep 1
done
for pid in "${P2B_PIDS[@]}"; do wait "$pid" || true; done

[ -n "$(stopped)" ] && { log "STOPPED during Phase 2b"; exit 3; }

"$PY" "$TREE_FINAL/perf/bzg_final/read_final.py" conc "$R/conc-w16" "$R/abba-w16" > "$R/conc-w16/summary.txt" 2>&1
RC_CONC=$?
cat "$R/conc-w16/summary.txt"
date -u +%FT%TZ > "$R/final.done"
log "BZG_FINAL DONE rc_conc=$RC_CONC"
exit $RC_CONC
