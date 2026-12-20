#!/bin/bash
# rfn-wh-t2: single resumable prio-1 .108 job:
#   1. Screen v3 (bfp8 z, nogb + retile_batch + sbw4 vs base, shifted-mean parity, T2STATS, T2_ABL)
#   2. Whole-design D-rfn-252 single-chip alternating ABBA at 336 b4 (3 pairs: base cand | cand base | base cand)
#      base = WH_NORMAL_LEVERS (TT_BIO_LEVERS unset)
#      cand = +t2_ln_nogb,+t2_retile_batch,+t2_sbw4
#   3. Gate: stops cleanly without wasting chip time if 3-pair ABBA mean saving < 0.20 s/d.
#   4. On PASS (>= 0.20 s/d): runs official n=32 binder grade chunks (seeds 1010/1012/1110/1112).
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t2
T=${TREE:?TREE unset}
CHIP=${CHIP:?CHIP unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/abba
mkdir -p "$OUT" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/abba.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

set_arm_env() {
  unset TT_BIO_LEVERS
  case "$1" in
    base) ;;
    cand) export TT_BIO_LEVERS="+t2_ln_nogb,+t2_retile_batch,+t2_sbw4" ;;
    *) echo "unknown arm: $1" >&2; return 2 ;;
  esac
}

# 1. Screen v3 (once)
if [ ! -f "$OUT/screen3.done" ]; then
  say "RUN screen3 chip=$CHIP"
  mkdir -p "$OUT/screen3"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$OUT/screen3/cell" 420 -- \
    env PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wht2/t2pk_screen_v3.py" --n 352 --b 4 --reps 12 --rounds 3 \
      --out "$OUT/screen3/screen.jsonl"
  rc=$?
  say "END screen3 rc=$rc"
  [ "$rc" = 0 ] && touch "$OUT/screen3.done" || exit "$rc"
fi

run_one() {  # tag batch batches seed arm tmo
  local tag=$1 batch=$2 batches=$3 seed=$4 arm=$5 tmo=$6
  local d="$OUT/$tag"
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  set_arm_env "$arm" || return $?
  say "RUN $tag chip=$CHIP arm=$arm batch=$batch batches=$batches seed=$seed env=$(env | grep '^TT_BIO_' | sort | tr '\n' ' ')"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wht2/fair_counted.py" \
      --spec "$S336" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch "$batch" --batches "$batches" \
      --max-attempts "$batches" --seed "$seed" --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

# 2. Whole-design D-rfn-252 single-chip alternating ABBA at 336 b4 (3 pairs)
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
    run_one "abba_by_chip/${p}_c${CHIP}/${a1}" 4 1 1000 "$a1" 600 || exit $?
  fi
  if [ -f "$c2/done" ]; then
    say "SKIP abba_${p}_${a2} (done chip=$CHIP)"
  else
    run_one "abba_by_chip/${p}_c${CHIP}/${a2}" 4 1 1000 "$a2" 600 || exit $?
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

# 3. Check 0.20 s/d kill line before spending chip time on grading.
python3 - "$OUT" <<'PY' | tee -a "$OUT/abba.log"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
deltas = []
rows = []
def warm_design_s_d(d):
    recs = [json.loads(l) for l in (d / "runs.jsonl").read_text().splitlines() if l.strip()]
    warm = [r for r in recs if r.get("kind") == "warm" and r.get("phase") == "measure"]
    if not warm:
        raise RuntimeError(f"no warm measure record in {d}/runs.jsonl")
    r = warm[-1]
    return r["design_s"] / r["designs"], r.get("aiclk_mhz"), r.get("digest", "")[:16]

for p in ("p1", "p2", "p3"):
    sb, mb, db = warm_design_s_d(out / f"abba_{p}_base")
    sc, mc, dc = warm_design_s_d(out / f"abba_{p}_cand")
    d = sc - sb
    deltas.append(d)
    rows.append({"pair": p, "base_s_d": round(sb, 4), "cand_s_d": round(sc, 4), "delta_s_d": round(d, 4),
                 "base_mhz": mb, "cand_mhz": mc, "base_dig": db, "cand_dig": dc})
mean_d = sum(deltas) / len(deltas)
verdict = {"pairs": rows, "mean_delta_s_d": round(mean_d, 4), "pass_kill_line": mean_d <= -0.20}
(out / "abba_gate.json").write_text(json.dumps(verdict, indent=2) + "\n")
print("ABBA_GATE", json.dumps(verdict), flush=True)
sys.exit(0 if verdict["pass_kill_line"] else 42)
PY
gate_rc=${PIPESTATUS[0]}
if [ "$gate_rc" = 42 ]; then
  say "ABBA_GATE_KILLED (mean saving < 0.20 s/d); skipping grade"
  touch "$OUT/ALL_DONE"
  exit 0
elif [ "$gate_rc" != 0 ]; then
  say "ABBA_GATE_ERR rc=$gate_rc"
  exit "$gate_rc"
fi

# 4. Official n=32 binder grade chunks (8 designs/chunk x 4 = 32 designs/arm)
grade_chunk() {  # tag arm seed
  local tag=$1 arm=$2 seed=$3
  local d="$OUT/$tag"
  if [ -f "$d/done" ]; then
    say "SKIP $tag (done)"
  else
    run_one "$tag" 4 2 "$seed" "$arm" 900 || exit $?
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
