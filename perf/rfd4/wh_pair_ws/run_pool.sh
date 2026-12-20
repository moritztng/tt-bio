#!/bin/bash
# rfn-wh-pair-ws: single resumable prio-1 .108 verification job.
# Runs under run_cell.sh (records aiclk.tsv, nodes.txt, run.log, harness.log):
#   0. check_modes.py (card-free mode check)
#   1. Multi-shape smokes (defaults unset): 128 b8, 256 b4, 512 b1, 352 b4 normal, 352 b4 --fast
#   2. Whole-design D-rfn-252 single-chip alternating ABBA at 336 b4 (3 pairs: base cand | cand base | base cand)
#      base = origin/main@5b25217d0e defaults (TT_BIO_LEVERS=-pair_block_lofi_h2)
#      cand = new WH defaults with pair_block_lofi_h2 on (TT_BIO_LEVERS unset)
#   3. Official n=32 binder grade legs at 336 b4: (base-a, cand-a) seeds 1010/1012; (cand-b, base-b) seeds 1110/1112
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-pair-ws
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
  unset TT_BIO_LEVERS
}

set_arm_env() {
  clear_env
  case "$1" in
    base) export TT_BIO_LEVERS="-pair_block_lofi_h2" ;;
    cand) ;;
    *) echo "unknown arm: $1" >&2; return 2 ;;
  esac
}

run_one() {  # tag spec batch batches seed arm mode(normal|fast) timeout_s
  local tag=$1 spec=$2 batch=$3 batches=$4 seed=$5 arm=$6 mode=$7 tmo=$8
  local d="$OUT/$tag"
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  set_arm_env "$arm" || return $?
  local fflag=""
  [ "$mode" = "fast" ] && fflag="--fast"
  say "RUN $tag chip=$CHIP arm=$arm mode=$mode batch=$batch batches=$batches seed=$seed env=$(env | grep '^TT_BIO_' | sort | tr '\n' ' ')"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_pair_ws/fair_counted.py" $fflag \
      --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch "$batch" --batches "$batches" \
      --max-attempts "$batches" --seed "$seed" --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

smoke_one() {  # tag spec batch batches seed mode tmo
  local tag=$1
  [ -f "$OUT/$tag/done" ] && { say "SKIP $tag (done)"; return 0; }
  run_one "$tag" "$2" "$3" "$4" "$5" cand "$6" "$7"
}

# 0. Card-free mode check
if [ ! -f "$OUT/check_modes.done" ]; then
  clear_env
  PYTHONPATH="$T" python3 "$T/perf/rfd4/wh_pair_ws/check_modes.py" > "$OUT/check_modes.json" || exit $?
  touch "$OUT/check_modes.done"
  say "PASS check_modes"
fi

# 1. Multi-shape smokes (defaults unset)
smoke_one smoke_128_b8_normal "$R/specs/rfd4_S128.yaml" 8 1 1000 normal 600 || exit $?
smoke_one smoke_256_b4_normal "$R/specs/rfd4_S256.yaml" 4 1 1000 normal 600 || exit $?
smoke_one smoke_512_b1_normal "$R/specs/rfd4_S512.yaml" 1 1 1000 normal 600 || exit $?
smoke_one smoke_352_b4_normal "$R/specs/rfd4_S352.yaml" 4 1 1000 normal 600 || exit $?
smoke_one smoke_352_b4_fast   "$R/specs/rfd4_S352.yaml" 4 1 1000 fast   600 || exit $?

# 2. Whole-design D-rfn-252 single-chip alternating ABBA at 336 b4 (3 pairs, 6 legs)
pair_abba() {  # pair_name a1 a2
  local p=$1 a1=$2 a2=$3
  local d1="$OUT/abba_${p}_${a1}" d2="$OUT/abba_${p}_${a2}"
  if [ -f "$d1/done" ] && [ -f "$d2/done" ] && cmp -s "$d1/chip" "$d2/chip"; then
    say "SKIP abba_$p (done same chip)"
    return 0
  fi
  local cdir="$OUT/abba_by_chip/${p}_c${CHIP}"
  mkdir -p "$cdir"
  local c1="$cdir/${a1}" c2="$cdir/${a2}"
  if [ -f "$c1/done" ]; then
    say "SKIP abba_${p}_${a1} (done chip=$CHIP)"
  else
    run_one "abba_by_chip/${p}_c${CHIP}/${a1}" "$S336" 4 1 1000 "$a1" normal 600 || exit $?
  fi
  if [ -f "$c2/done" ]; then
    say "SKIP abba_${p}_${a2} (done chip=$CHIP)"
  else
    run_one "abba_by_chip/${p}_c${CHIP}/${a2}" "$S336" 4 1 1000 "$a2" normal 600 || exit $?
  fi
  if [ -f "$c1/done" ] && [ -f "$c2/done" ]; then
    rm -rf "$d1" "$d2"
    cp -a "$c1" "$d1"
    cp -a "$c2" "$d2"
    say "DONE abba_$p (chip=$CHIP)"
  fi
}
pair_abba p1 base cand
pair_abba p2 cand base
pair_abba p3 base cand

# 3. Official n=32 binder grade legs at 336 b4 (8 designs per chunk x 4 = 32 designs/arm)
grade_chunk() {  # tag arm seed
  local tag=$1 arm=$2 seed=$3
  local d="$OUT/$tag"
  if [ -f "$d/done" ]; then
    say "SKIP $tag (done)"
  else
    run_one "$tag" "$S336" 4 2 "$seed" "$arm" normal 900 || exit $?
  fi
}
grade_chunk grade_base_a0 base 1010
grade_chunk grade_cand_a0 cand 1010
grade_chunk grade_base_a1 base 1012
grade_chunk grade_cand_a1 cand 1012
grade_chunk grade_cand_b0 cand 1110
grade_chunk grade_base_b0 base 1110
grade_chunk grade_cand_b1 cand 1112
grade_chunk grade_base_b1 base 1112

touch "$OUT/ALL_DONE"
say "ALL_DONE"
