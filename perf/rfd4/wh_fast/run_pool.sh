#!/bin/bash
# rfn-wh-fast: single resumable prio-1 .108 verification job.
# Verifies WH_FAST_LEVERS == WH_NORMAL_LEVERS across 352 b4, 336 b4, 128 b8, 256 b4, 512 b1.
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-fast
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/verify
mkdir -p "$OUT" "$R/specs" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

# Derive 128/256/352/512 specs from rfd4_S336.yaml (target chain A = 115 tokens).
S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
for t in 128 256 352 512; do
  b=$((t - 115))
  sed -e "s|\"221-221, |\"$b-$b, |" \
      -e "s|input: \.\./\.\./|input: $T/perf/|" \
      "$S336" > "$R/specs/rfd4_S$t.yaml"
done

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/verify.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

clear_env() {
  unset TT_BIO_LEVERS TT_BIO_OR_GRAN TT_BIO_OR_WFL TT_BIO_OR_DST2 TT_BIO_OR_ACC4 TT_BIO_OR_STATS_FAST TT_BIO_OR_FAST_PJ
}

run_one() {  # tag spec batch batches seed mode(normal|fast) timeout_s
  local tag=$1 spec=$2 batch=$3 batches=$4 seed=$5 mode=$6 tmo=$7
  local d="$OUT/$tag"
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  clear_env
  local fflag=""
  [ "$mode" = "fast" ] && fflag="--fast"
  say "RUN $tag chip=$CHIP mode=$mode batch=$batch batches=$batches seed=$seed"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_promote/fair_counted.py" $fflag \
      --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch "$batch" --batches "$batches" \
      --max-attempts "$batches" --seed "$seed" --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

run_if_needed() {  # tag spec batch batches seed mode tmo
  local tag=$1
  [ -f "$OUT/$tag/done" ] && { say "SKIP $tag (done)"; return 0; }
  run_one "$tag" "$2" "$3" "$4" "$5" "$6" "$7"
}

# 0. Card-free mode check
if [ ! -f "$OUT/check_modes.done" ]; then
  clear_env
  PYTHONPATH="$T" python3 "$T/perf/rfd4/wh_promote/check_modes.py" > "$OUT/check_modes.json" || exit $?
  touch "$OUT/check_modes.done"
  say "PASS check_modes"
fi

# 1. Multi-shape --fast smokes (defaults unset)
run_if_needed smoke_128_b8_fast "$R/specs/rfd4_S128.yaml" 8 1 1000 fast 600 || exit $?
run_if_needed smoke_256_b4_fast "$R/specs/rfd4_S256.yaml" 4 1 1000 fast 600 || exit $?
run_if_needed smoke_512_b1_fast "$R/specs/rfd4_S512.yaml" 1 1 1000 fast 600 || exit $?

# 2. Same-chip paired --fast vs normal checks at 352 b4 and 336 b4
pair_check() {  # prefix spec batch seed tmo
  local p=$1 spec=$2 batch=$3 seed=$4 tmo=$5
  local dn="$OUT/${p}_normal" df="$OUT/${p}_fast"
  if [ -f "$dn/done" ] && [ -f "$df/done" ] && cmp -s "$dn/chip" "$df/chip"; then
    say "SKIP $p (done same chip)"
    return 0
  fi
  local cdir="$OUT/by_chip/${p}_c${CHIP}"
  mkdir -p "$cdir"
  local cn="$cdir/normal" cf="$cdir/fast"
  if [ -f "$cn/done" ]; then
    say "SKIP ${p}_normal (done chip=$CHIP)"
  else
    run_one "by_chip/${p}_c${CHIP}/normal" "$spec" "$batch" 1 "$seed" normal "$tmo" || exit $?
  fi
  if [ -f "$cf/done" ]; then
    say "SKIP ${p}_fast (done chip=$CHIP)"
  else
    run_one "by_chip/${p}_c${CHIP}/fast" "$spec" "$batch" 1 "$seed" fast "$tmo" || exit $?
  fi
  if [ -f "$cn/done" ] && [ -f "$cf/done" ]; then
    rm -rf "$dn" "$df"
    cp -a "$cn" "$dn"
    cp -a "$cf" "$df"
    say "DONE $p (chip=$CHIP)"
  fi
}

pair_check cmp_352_b4 "$R/specs/rfd4_S352.yaml" 4 1000 600
pair_check cmp_336_b4 "$S336" 4 1000 600

touch "$OUT/ALL_DONE"
say "ALL_DONE"
