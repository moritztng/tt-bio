#!/usr/bin/env bash
# rfn-bh-pair-ws verification suite on qb2 (Blackhole p300c, card 2):
#   0. check_modes.py (pins pair_block_lofi_h2 in BH_NORMAL_LEVERS/BH_FAST_LEVERS, off WH, in TRAIN_DROPS)
#   1. smoke_352_normal vs smoke_352_fast (verifies exact digest match with env unset)
#   2. Whole-design ABBA at 512 b4 + parity_512.json (OLD_BH vs default BH_NORMAL_LEVERS, env unset)
#   3. Whole-design ABBA at 256 b32 l16 (OLD_BH vs default env unset)
#   4. Whole-design ABBA at 128 b128 l64 (OLD_BH vs default env unset)
#   5. smoke_512_b16l2 (default env unset)
#   6. Optional official binder grade legs: 128 b16 l16, n=64/arm, seeds 1000/1010/1100/1110 (RUN_GRADE128=1 or room left)
#   7. check_cifs.py + summarize.py
#
# Usage: run_qb2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-2}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-pair-ws/run_qb2_c${CARD}}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-pair-ws"
ROOT="${ROOT:-$BASE_DIR/tree}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"
RUN_GRADE128="${RUN_GRADE128:-auto}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-pair-ws-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-4500}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 120 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }

echo "$(stamp) === bh-pair-ws start host=$(hostname) card=$CARD part=$PART root=$ROOT sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) window_s=$WINDOW_S run_grade128=$RUN_GRADE128 ==="

"$PY" "$ROOT/perf/rfd4/bh_pair_ws/check_modes.py"
OLD_BH="$("$PY" "$ROOT/perf/rfd4/bh_pair_ws/check_modes.py" --print-old-bh)"

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" need_s="$2" fast_flag="$3" levers="$4"; shift 4
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    echo "$(stamp) [skip window] $label ($(( DEADLINE - $(date +%s) ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  mkdir -p "$(dirname "$dir")"
  rm -rf "$dir"
  echo "$(stamp) [fair] $label fast=$fast_flag levers=${levers:+<explicit>}${levers:-<default>}"
  local -a cmd=("$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py")
  if [ "$fast_flag" = "1" ]; then cmd+=(--fast); fi
  cmd+=("${FAIR_BASE[@]}" "$@" --out "$dir")
  local rc=0
  if [ -n "$levers" ]; then
    timeout -s INT -k 60 1500 env TT_BIO_LEVERS="$levers" "${cmd[@]}" || rc=$?
  else
    timeout -s INT -k 60 1500 env -u TT_BIO_LEVERS "${cmd[@]}" || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

# 1. Padded/masked 352 b4 normal vs --fast smoke (default env unset)
C352=(--spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair smoke_352_normal 180 0 "" "${C352[@]}"
run_fair smoke_352_fast   180 1 "" "${C352[@]}"

if [ -f "$OUT/smoke_352_normal.done" ] && [ -f "$OUT/smoke_352_fast.done" ]; then
  "$PY" - "$OUT/smoke_352_normal/runs.jsonl" "$OUT/smoke_352_fast/runs.jsonl" <<'PY'
import json, sys
def med_digest(p):
    for ln in open(p):
        r = json.loads(ln)
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            return r.get("digest"), r.get("design_s"), r.get("aiclk_mhz")
    return None, None, None
dn, tn, cn = med_digest(sys.argv[1])
df, tf, cf = med_digest(sys.argv[2])
print(f"FAST_CHECK: normal={dn} ({tn}s @{cn}MHz) fast={df} ({tf}s @{cf}MHz) match={dn == df and dn is not None}")
if dn != df or dn is None:
    raise SystemExit("352 normal vs --fast digest mismatch")
PY
fi

# 2. Whole-design ABBA: 512 b4 (OLD_BH vs default BH_NORMAL_LEVERS) + parity_512.json
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 200 0 "$OLD_BH" "${C512[@]}"
run_fair abba512_b1 200 0 ""        "${C512[@]}"
run_fair abba512_b2 200 0 ""        "${C512[@]}"
run_fair abba512_a2 200 0 "$OLD_BH" "${C512[@]}"

# 3. Whole-design ABBA: 256 b32 l16
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 280 0 "$OLD_BH" "${C256[@]}"
run_fair abba256_b1 260 0 ""        "${C256[@]}"
run_fair abba256_b2 260 0 ""        "${C256[@]}"
run_fair abba256_a2 280 0 "$OLD_BH" "${C256[@]}"

# 4. Whole-design ABBA: 128 b128 l64
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 300 0 "$OLD_BH" "${C128[@]}"
run_fair abba128_b1 300 0 ""        "${C128[@]}"
run_fair abba128_b2 300 0 ""        "${C128[@]}"
run_fair abba128_a2 300 0 "$OLD_BH" "${C128[@]}"

# 5. High-batch 512 b16 l2 smoke (default env unset)
run_fair smoke_512_b16l2 500 0 "" --spec "$INP/pdl1-512.yaml" --batch 16 --lane-width 2 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card

# 6. Official binder grade legs: 128 b16 l16, n=64/arm, OLD_BH (a-*) vs default BH_NORMAL_LEVERS (b-*)
if [ "$RUN_GRADE128" != "0" ]; then
  G128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
  for s in 1000 1010 1100 1110; do
    run_fair "grade128/a-$s" 140 0 "$OLD_BH" "${G128[@]}" --seed "$s"
    run_fair "grade128/b-$s" 140 0 ""        "${G128[@]}" --seed "$s"
  done
fi

# 7. CIF finiteness + 512 A-vs-B parity + summary
SMOKE_DIRS=()
for d in smoke_352_normal smoke_352_fast smoke_512_b16l2 abba512_b1 abba256_b1 abba128_b1; do
  [ -d "$OUT/$d" ] && SMOKE_DIRS+=("$OUT/$d")
done
if [ "${#SMOKE_DIRS[@]}" -gt 0 ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "${SMOKE_DIRS[@]}" --out "$OUT/smoke_cifs.json"
fi
if [ -d "$OUT/abba512_b1" ] && [ -d "$OUT/abba512_a1" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/abba512_b1" --pair-ref "$OUT/abba512_a1" --out "$OUT/parity_512.json"
fi
"$PY" "$ROOT/perf/rfd4/bh_pair_ws/summarize.py" "$OUT"

echo "$(stamp) === bh-pair-ws ALLDONE ==="
