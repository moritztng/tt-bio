#!/bin/bash
# rfn-wh-t2-v2 follow-up: re-verify WH t2_sig_lut2 bf16-z guard on new tree + quick 512 b1 base-vs-lut2 A/B.
# Usage: TREE=<path> CHIP=<chip> bash perf/rfd4/wh_t2_v2/run_guard_and_512_pool.sh
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t2-v2
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/guard_512
mkdir -p "$OUT" "$R/specs"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
sed -e 's|"221-221, |"397-397, |' \
    -e "s|input: \.\./\.\./|input: $T/perf/|" \
    "$S336" > "$R/specs/rfd4_S512.yaml"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/run.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

# 1. Re-run lut2_guard_check.py (asserts bf16_lut2 sigpoly==2 guarded, bfp8_lut2 sigpoly==3 enabled)
if [ ! -f "$OUT/lut2_guard.done" ]; then
  unset TT_BIO_LEVERS
  mkdir -p "$OUT/lut2_guard"
  chip_tag > "$OUT/lut2_guard/chip"
  say "RUN lut2_guard chip=$CHIP"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$OUT/lut2_guard/cell" 300 -- \
    env TT_BIO_CACHE="$CACHE" PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_t2_v2/lut2_guard_check.py" --out "$OUT/lut2_guard/result.json"
  rc=$?
  say "END lut2_guard rc=$rc"
  [ "$rc" = 0 ] || exit "$rc"
  touch "$OUT/lut2_guard.done"
fi

# 2. Same-chip 512 b1 AB (base vs +t2_sig_lut2) to isolate the +1.45 s delta vs .108 chip 5
run_512() {
  local tag=$1 arm=$2
  local d="$OUT/$tag"
  [ -f "$d/done" ] && { say "SKIP $tag (done)"; return 0; }
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  unset TT_BIO_LEVERS
  [ "$arm" = "cand" ] && export TT_BIO_LEVERS="+t2_sig_lut2"
  say "RUN $tag chip=$CHIP arm=$arm"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" 600 -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_t2_v2/fair_counted.py" \
      --spec "$R/specs/rfd4_S512.yaml" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch 1 --batches 1 --max-attempts 1 --seed 1000 --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

run_512 p1_base base || exit $?
run_512 p1_cand cand || exit $?
run_512 p2_cand cand || exit $?
run_512 p2_base base || exit $?

touch "$OUT/ALL_DONE"
say "ALL_DONE"
