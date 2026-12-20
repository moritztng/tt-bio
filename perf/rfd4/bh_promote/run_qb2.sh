#!/usr/bin/env bash
# rfn-bh-promote verification suite on qb2 (Blackhole p300c, booked card 2).
# Runs:
#   0. check_modes.py (pins 16 promoted levers, forbids tok_min_mm/t1_stats/t1_fgmask, training isolation)
#   1. Multi-shape smoke + finite check: 352 b4 normal vs --fast, 512 b16 l2
#   2. Whole-design ABBA at 128 b128 l64 (old NORMAL_LEVERS vs default BH_NORMAL_LEVERS, env unset)
#   3. Official binder grade legs at 128 b16 l16 (n=64/arm, seeds 1000/1010/1100/1110)
#   4. Whole-design ABBA at 256 b32 l16 and 512 b4 (default BH_NORMAL_LEVERS vs old NORMAL_LEVERS)
#   5. CIF finiteness + 512 parity + 352 normal-vs-fast digest check
#   6. Optional diagnostic (only if time remains): t1_ln_nogb, trimul_t1_xn8, trimul_t1_wpair, trimul_t1_gwrp4
#
# Usage: run_qb2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-2}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-promote/run1_qb2_c${CARD}}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-promote-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-4500}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 120 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }

echo "$(stamp) === bh-promote start host=$(hostname) card=$CARD part=$PART root=$ROOT sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) window_s=$WINDOW_S ==="

"$PY" "$ROOT/perf/rfd4/bh_promote/check_modes.py"
OLD_NORMAL="$("$PY" "$ROOT/perf/rfd4/bh_promote/check_modes.py" --print-old)"
NEW_NORMAL="$("$PY" "$ROOT/perf/rfd4/bh_promote/check_modes.py" --print-new)"
echo "$(stamp) OLD_NORMAL=$OLD_NORMAL"
echo "$(stamp) NEW_NORMAL=$NEW_NORMAL"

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
  echo "$(stamp) [fair] $label fast=$fast_flag levers=${levers:-<default>}"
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

# 1. Multi-shape smoke: 352 b4 normal vs --fast + 512 b16 lane 2 (default BH_NORMAL_LEVERS, env unset)
run_fair smoke_352_normal 180 0 "" --spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_fair smoke_352_fast   180 1 "" --spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_fair smoke_512_b16l2  540 0 "" --spec "$INP/pdl1-512.yaml" --batch 16 --lane-width 2 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card

# 2. Whole-design ABBA: 128 b128 l64 (old NORMAL_LEVERS vs default BH_NORMAL_LEVERS; b1 doubles as smoke)
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 360 0 "$OLD_NORMAL" "${C128[@]}"
run_fair abba128_b1 300 0 ""            "${C128[@]}"
run_fair abba128_b2 300 0 ""            "${C128[@]}"
run_fair abba128_a2 360 0 "$OLD_NORMAL" "${C128[@]}"

# 3. Official binder grade legs: 128 b16 l16, n=64/arm, old NORMAL_LEVERS (a-*) vs default BH_NORMAL_LEVERS (b-*)
G128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
for s in 1000 1010 1100 1110; do
  run_fair "grade128/a-$s" 240 0 "$OLD_NORMAL" "${G128[@]}" --seed "$s"
  run_fair "grade128/b-$s" 240 0 ""            "${G128[@]}" --seed "$s"
done

# 4. Whole-design ABBA: 256 b32 l16 and 512 b4 (b1 doubles as smoke)
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 300 0 "$OLD_NORMAL" "${C256[@]}"
run_fair abba256_b1 260 0 ""            "${C256[@]}"
run_fair abba256_b2 260 0 ""            "${C256[@]}"
run_fair abba256_a2 300 0 "$OLD_NORMAL" "${C256[@]}"

C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 220 0 "$OLD_NORMAL" "${C512[@]}"
run_fair abba512_b1 200 0 ""            "${C512[@]}"
run_fair abba512_b2 200 0 ""            "${C512[@]}"
run_fair abba512_a2 220 0 "$OLD_NORMAL" "${C512[@]}"

# 5. CIF finiteness + 352 normal-vs-fast digest check + 512 A-vs-B parity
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

SMOKE_DIRS=()
for d in smoke_352_normal smoke_352_fast smoke_512_b16l2 abba128_b1 abba256_b1 abba512_b1; do
  [ -d "$OUT/$d" ] && SMOKE_DIRS+=("$OUT/$d")
done
if [ "${#SMOKE_DIRS[@]}" -gt 0 ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "${SMOKE_DIRS[@]}" --out "$OUT/smoke_cifs.json"
fi
if [ -d "$OUT/abba512_b1" ] && [ -d "$OUT/abba512_a1" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/abba512_b1" --pair-ref "$OUT/abba512_a1" --out "$OUT/parity_512.json"
fi

# 6. Optional diagnostic (does not block V6+S3 flip): T1 WH levers opt-in on BH 128/256/512
for lev in t1_ln_nogb trimul_t1_xn8 trimul_t1_wpair trimul_t1_gwrp4; do
  run_fair "diag_${lev}_128" 240 0 "$NEW_NORMAL,$lev" --spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
  run_fair "diag_${lev}_256" 240 0 "$NEW_NORMAL,$lev" --spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
  run_fair "diag_${lev}_512" 200 0 "$NEW_NORMAL,$lev" --spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
done

echo "$(stamp) === bh-promote ALLDONE ==="
