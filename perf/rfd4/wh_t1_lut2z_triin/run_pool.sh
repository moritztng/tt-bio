#!/bin/bash
# rfn-wh-t1-lut2z-triin: single resumable prio-1 .103 lend-pool job for opt-in WH `t1_lut2z_ns`.
#   0. Card-free check_modes.py + unit tests
#   1. 3-pair alternating single-chip D-rfn-252 ABBA at 336 b4 (6 legs: a1, b1, b2, a2, a3, b3)
#   2. Multi-shape smokes (+t1_lut2z_ns): 128 b8, 256 b4, 512 b1, 336 b1, 352 b4 normal, 352 b4 --fast
#   3. Official n=32 binder grade chunks at 336 b4 (4 chunks x 8 warm designs = 32 designs/arm)
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t1-lut2z-triin
T=${TREE:?TREE unset}
CACHE=${CACHE:-/home/ubuntu/japanfold/cache}
OUT=$R/out/full
mkdir -p "$OUT" "$R/specs" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
for t in 128 256 352 512; do
  b=$((t - 115))
  sed -e "s|\"221-221, |\"$b-$b, |" \
      -e "s|input: \.\./\.\./|input: $T/perf/|" \
      "$S336" > "$R/specs/rfd4_S$t.yaml"
done

export TT_BIO_CACHE="${TT_BIO_CACHE:-$CACHE/weights}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-$CACHE/weights}"
export HF_HOME="${HF_HOME:-$CACHE/huggingface}"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/run.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

run_one() {  # tag spec batch batches seed arm mode(normal|fast) timeout_s
  local tag=$1 spec=$2 batch=$3 batches=$4 seed=$5 arm=$6 mode=$7 tmo=$8
  local d="$OUT/$tag"
  [ -f "$d/done" ] && { say "SKIP $tag (done)"; return 0; }
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  local fflag=""
  [ "$mode" = "fast" ] && fflag="--fast"
  say "RUN $tag chip=$CHIP arm=$arm mode=$mode batch=$batch batches=$batches seed=$seed"
  if [ "$arm" = "cand" ]; then
    TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
      env TT_BIO_LEVERS="+t1_lut2z_ns" PYTHONPATH="$T:$T/perf" \
      python "$T/perf/rfd4/wh_t1_lut2z_triin/fair_counted.py" $fflag \
        --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
        --max-foreign-cores 60 --quiet-timeout 0 \
        --batch "$batch" --batches "$batches" --max-attempts "$batches" \
        --seed "$seed" --out "$d/fair"
  else
    TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
      env -u TT_BIO_LEVERS PYTHONPATH="$T:$T/perf" \
      python "$T/perf/rfd4/wh_t1_lut2z_triin/fair_counted.py" $fflag \
        --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
        --max-foreign-cores 60 --quiet-timeout 0 \
        --batch "$batch" --batches "$batches" --max-attempts "$batches" \
        --seed "$seed" --out "$d/fair"
  fi
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

# 0. Card-free checks
if [ ! -f "$OUT/checks.done" ]; then
  unset TT_BIO_LEVERS
  PYTHONPATH="$T" python3 "$T/perf/rfd4/wh_pair_ws/check_modes.py" > "$OUT/check_modes.json" || exit $?
  TT_VISIBLE_DEVICES="" PYTHONPATH="$T" python - <<'PY' > "$OUT/unit_tests.log" 2>&1 || exit $?
import tests.test_rfd4_wh_t1_lut2z_ns as m
for name in ("test_t1_lut2z_ns_is_opt_in_only", "test_gate_lut2z_rows_pipelined", "test_build_t1_accepts_sigpoly_ov"):
    getattr(m, name)()
print("OK: 3 unit tests passed")
PY
  touch "$OUT/checks.done"
  say "CHECKS OK"
fi

# 1. 3-pair alternating single-chip D-rfn-252 ABBA at 336 b4 (warm s1010/s1011)
#    Reuse pair 1 (a1/b1), pair 2 (b2/a2), pair 3 (a3/b3) -> 6 legs.
run_one abba_a1_base "$S336" 4 2 1000 base normal 900 || exit $?
run_one abba_b1_cand "$S336" 4 2 1000 cand normal 900 || exit $?
run_one abba_b2_cand "$S336" 4 2 1000 cand normal 900 || exit $?
run_one abba_a2_base "$S336" 4 2 1000 base normal 900 || exit $?
run_one abba_a3_base "$S336" 4 2 1000 base normal 900 || exit $?
run_one abba_b3_cand "$S336" 4 2 1000 cand normal 900 || exit $?

# 2. Multi-shape smokes (+t1_lut2z_ns)
run_one smoke_128_b8 "$R/specs/rfd4_S128.yaml" 8 2 1000 cand normal 900 || exit $?
run_one smoke_256_b4 "$R/specs/rfd4_S256.yaml" 4 2 1000 cand normal 900 || exit $?
run_one smoke_512_b1 "$R/specs/rfd4_S512.yaml" 1 2 1000 cand normal 900 || exit $?
run_one smoke_336_b1 "$S336" 1 2 1000 cand normal 900 || exit $?
run_one smoke_352_b4_norm "$R/specs/rfd4_S352.yaml" 4 2 1000 cand normal 900 || exit $?
run_one smoke_352_b4_fast "$R/specs/rfd4_S352.yaml" 4 2 1000 cand fast 900 || exit $?

# 3. Official n=32 binder grade chunks (4 x b4 x 2 batches = 32 warm designs/arm)
#    Reuse abba_a1_base/abba_b1_cand for chunk a0 (seed 1000 -> warm 1010/1011).
run_one grade_cand_a1 "$S336" 4 2 1002 cand normal 900 || exit $?
run_one grade_base_a1 "$S336" 4 2 1002 base normal 900 || exit $?
run_one grade_base_b0 "$S336" 4 2 1100 base normal 900 || exit $?
run_one grade_cand_b0 "$S336" 4 2 1100 cand normal 900 || exit $?
run_one grade_cand_b1 "$S336" 4 2 1102 cand normal 900 || exit $?
run_one grade_base_b1 "$S336" 4 2 1102 base normal 900 || exit $?

touch "$OUT/ALL_DONE"
say "ALL_DONE"
