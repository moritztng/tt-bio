#!/bin/bash
# rfn-wh-t1-or: single resumable prio-1 .108 verification job.
#   1. Standalone unit parity + latency benchmark at 352 b4 bfp8 (AICLK sampled)
#   2. Whole-design D-rfn-252 single-chip alternating ABBA at 336 b4 (3 pairs)
#      base = current WH defaults (TT_BIO_LEVERS unset)
#      cand = current WH defaults + trimul_t1_or (TT_BIO_LEVERS=+trimul_t1_or)
#   3. Official n=32 binder grade legs at 336 b4 (only if ABBA median delta >= 0.25 s/d)
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t1-or
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/verify
mkdir -p "$OUT" "$R/specs" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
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
    base) ;;
    cand) export TT_BIO_LEVERS="+trimul_t1_or" ;;
    *) echo "unknown arm: $1" >&2; return 2 ;;
  esac
}

# 1. Standalone unit parity + latency comparison
if [ ! -f "$OUT/unit.done" ]; then
  rm -rf "$OUT/unit"; mkdir -p "$OUT/unit"
  chip_tag > "$OUT/unit/chip"
  clear_env
  say "RUN unit chip=$CHIP"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$OUT/unit/cell" 300 -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_t1_or/bench_t1_or.py" --n 352 --batch 4 --reps 10 --out "$OUT/unit/unit.json"
  rc=$?
  say "END unit rc=$rc"
  [ "$rc" = 0 ] || exit "$rc"
  touch "$OUT/unit.done"
fi

run_one() {  # tag spec batch batches seed arm mode tmo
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
    python "$T/perf/rfd4/wh_t1_or/fair_counted.py" $fflag \
      --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch "$batch" --batches "$batches" \
      --max-attempts "$batches" --seed "$seed" --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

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

# Gate n=32 grade on kill criterion (>= 0.25 s/d median saving).
gate=$(python3 - "$OUT" <<'PY'
import json, os, statistics, sys
out = sys.argv[1]
def s_per_d(d):
    p = os.path.join(d, "runs.jsonl")
    if not os.path.exists(p):
        return None
    vals = []
    for ln in open(p):
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get("kind") == "warm" and r.get("phase") == "measure" and "discard" not in r:
            if r.get("designs") and r.get("wall_s") is not None:
                vals.append(float(r["wall_s"]) / float(r["designs"]))
    return statistics.median(vals) if vals else None
deltas = []
pairs = {}
for p in ("p1", "p2", "p3"):
    b = s_per_d(os.path.join(out, f"abba_{p}_base"))
    c = s_per_d(os.path.join(out, f"abba_{p}_cand"))
    pairs[p] = {"base": b, "cand": c, "delta": (b - c) if (b is not None and c is not None) else None}
    if b is not None and c is not None:
        deltas.append(b - c)
print(json.dumps({"pairs": pairs, "deltas": deltas, "med": statistics.median(deltas) if deltas else None}))
PY
)
say "ABBA_GATE $gate"
med_ok=$(python3 -c 'import json, sys; g=json.loads(sys.argv[1]); print("1" if g["med"] is not None and g["med"] >= 0.25 else "0")' "$gate")
if [ "$med_ok" != "1" ]; then
  say "KILL_BELOW_0.25_S_D $gate"
  touch "$OUT/ALL_DONE"
  exit 0
fi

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
