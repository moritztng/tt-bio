#!/usr/bin/env bash
# rfn-bh-t1 s2 verification suite on qb2 (Blackhole p300c, card 2):
#   0. check_modes.py (pins BH_NORMAL_LEVERS=55, BH_FAST_LEVERS=55, BH_T1_LEVERS=4, training isolation)
#   1. smoke_352_normal vs smoke_352_fast (verifies masked 352 fallback wpair=2,pair4=0 and exact digest match)
#   2. Official binder grade legs: 128 b16 l16, n=64/arm, seeds 1000/1010/1100/1110
#      a-* = OLD_BH_NORMAL (51 levers), b-* = default BH_NORMAL_LEVERS (55 levers, env unset)
#   3. Clean >=1200 MHz ABBA re-check at 256 b32 l16 and 128 b128 l64 (OLD_BH_NORMAL vs default env unset)
#   4. smoke_512_b16l2 (default env unset)
#   5. Optional 256 ablations (nx, nxw) if window time remains (checks wpair/gwrp4 bit-exactness on 256)
#   6. check_cifs.py + summarize_s2.py
#
# Usage: run_qb2_s2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-2}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-t1/s2_qb2_c${CARD}}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t1"
ROOT="${ROOT:-$BASE_DIR/tree_s2}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-t1-qb2-s2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-4500}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 120 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }

echo "$(stamp) === bh-t1 s2 start host=$(hostname) card=$CARD part=$PART root=$ROOT sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) window_s=$WINDOW_S ==="

"$PY" "$ROOT/perf/rfd4/bh_t1/check_modes.py"
OLD_BH="$("$PY" "$ROOT/perf/rfd4/bh_t1/check_modes.py" --print-old-bh)"
NX="$OLD_BH,t1_ln_nogb,trimul_t1_xn8"
NXW="$OLD_BH,t1_ln_nogb,trimul_t1_xn8,trimul_t1_wpair"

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

# 1. Padded/masked 352 b4 normal vs --fast smoke (default env unset; pair4 falls back cleanly to 0)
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

# 2. Official binder grade legs: 128 b16 l16, n=64/arm, OLD_BH_NORMAL (a-*) vs default BH_NORMAL_LEVERS (b-*)
G128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
for s in 1000 1010 1100 1110; do
  run_fair "grade128/a-$s" 150 0 "$OLD_BH" "${G128[@]}" --seed "$s"
  run_fair "grade128/b-$s" 150 0 ""        "${G128[@]}" --seed "$s"
done

# 3. Clean >=1200 MHz ABBA re-check at 256 b32 l16 and 128 b128 l64
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 280 0 "$OLD_BH" "${C256[@]}"
run_fair abba256_b1 260 0 ""        "${C256[@]}"
run_fair abba256_b2 260 0 ""        "${C256[@]}"
run_fair abba256_a2 280 0 "$OLD_BH" "${C256[@]}"

C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 320 0 "$OLD_BH" "${C128[@]}"
run_fair abba128_b1 300 0 ""        "${C128[@]}"
run_fair abba128_b2 300 0 ""        "${C128[@]}"
run_fair abba128_a2 320 0 "$OLD_BH" "${C128[@]}"

# 4. High-batch 512 b16 l2 smoke (default env unset)
run_fair smoke_512_b16l2 540 0 "" --spec "$INP/pdl1-512.yaml" --batch 16 --lane-width 2 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card

# 5. Optional 256 stepwise/bit-exactness checks if room remains
run_fair abl_nx_256  280 0 "$NX"  "${C256[@]}"
run_fair abl_nxw_256 280 0 "$NXW" "${C256[@]}"

# 6. CIF finiteness + summary
SMOKE_DIRS=()
for d in smoke_352_normal smoke_352_fast smoke_512_b16l2 abba256_b1 abba128_b1; do
  [ -d "$OUT/$d" ] && SMOKE_DIRS+=("$OUT/$d")
done
if [ "${#SMOKE_DIRS[@]}" -gt 0 ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "${SMOKE_DIRS[@]}" --out "$OUT/smoke_cifs_s2.json"
fi
"$PY" "$ROOT/perf/rfd4/bh_t1/summarize_s2.py" "$OUT"

echo "$(stamp) === bh-t1 s2 ALLDONE ==="
