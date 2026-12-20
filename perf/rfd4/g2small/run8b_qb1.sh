#!/usr/bin/env bash
# Run 8B: the 256-cell legs of Run 8, moved off the booked card-3 window and onto qb1 card 1, which
# was free from 14:51Z to 20:01Z. 256 has already cleared its 1.35x bar (Run 7: b32 1.3714x, graded
# PASS), so these legs are the lower-priority half: the fgmask/stats/stats2 bracket at 256, a second
# card's reading of the b32 headline, the knob-env landing question, the host gap split and the
# width curve past b32. Every ratio carries its own base on this card; no card-2 or card-3 number is
# ever a denominator here.
set -euo pipefail
CARD="${1:-1}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out8b}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r8b"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-14400}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 180 ))}"
LEG_S="${LEG_S:-700}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === Run 8B start host=$(hostname) card=$CARD load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V6_FG="${V6_LOFI},${V6_TOK},+trimul_t1_fgmask,+trimul_t1_stats"
V6_FGS2="${V6_FG},+trimul_t1_stats2"

PART="${PART:-p150a-dev}"
FAIR256=(--spec "$SPEC256" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1"; shift
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$LEG_S"; then echo "$(stamp) [skip window] $label, $(( DEADLINE - $(date +%s) ))s left"; return 0; fi
  echo "$(stamp) [fair] $label"
  if timeout -s INT -k 60 "${LEG_TIMEOUT:-2400}" env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@"; then
    touch "$OUT/$label.done"
  else
    echo "$(stamp) [fair] $label FAILED rc=$?"
  fi
}

run_gap() {
  local label="$1"; shift
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room 800; then echo "$(stamp) [skip window] $label, $(( DEADLINE - $(date +%s) ))s left"; return 0; fi
  echo "$(stamp) [gap_diag] $label"
  if timeout -s INT -k 60 2000 env "${COMMON_ENV[@]}" "$PY" "$ROOT/perf/rfd4/g2small/gap_diag.py" "$@"; then
    touch "$OUT/$label.done"
  else
    echo "$(stamp) [gap_diag] $label FAILED rc=$?"
  fi
}

fair256() { local label="$1" levers="$2" b="$3"; shift 3
  run_fair "$label" "$@" TT_BIO_LEVERS="$levers" \
    -- "${FAIR256[@]}" --batch "$b" --lane-width "$b" --heads-on-card --out "$OUT/fair_$label"; }
fair256l() { local label="$1" levers="$2" b="$3" lane="$4"; shift 4
  run_fair "$label" "$@" TT_BIO_LEVERS="$levers" \
    -- "${FAIR256[@]}" --batch "$b" --lane-width "$lane" --out "$OUT/fair_$label"; }

# The denominator first: every ratio below divides by this card's own main base.
run_fair "256_b8_base" -- "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_base"
# A B C A, back to back, so clock or host drift shows up as the V6-to-V6 bracket rather than a lever.
fair256 "256_b16_v6"     "${V6_LOFI},${V6_TOK}" 16 "${COMMON_ENV[@]}"
fair256 "256_b16_v6fg"   "${V6_FG}" 16 "${COMMON_ENV[@]}"
fair256 "256_b16_v6fgs2" "${V6_FGS2}" 16 "${COMMON_ENV[@]}"
fair256 "256_b16_v6_r2"  "${V6_LOFI},${V6_TOK}" 16 "${COMMON_ENV[@]}"
# The headline 256 reading is Run 7's b32 on card 2; this is a second card's copy of it.
LEG_S=900
fair256 "256_b32_v6" "${V6_LOFI},${V6_TOK}" 32 "${COMMON_ENV[@]}"
# Landing question: do the levers alone read the same without the six forced T1/T2 knobs?
LEG_S=700
fair256 "256_b16_v6_noenv" "${V6_LOFI},${V6_TOK}" 16
# Where the whole-design time that is not the card goes at 256.
run_gap "gap_256_b16" --spec "$SPEC256" --weights "$W" --batch 16 --levers "${V6_LOFI},${V6_TOK}" \
  --heads-on-card --out "$OUT/gap_256_b16_eager.json"
# Interleaved lanes (`sampler.run_lanes`): two lanes of 16 hide one lane's host half behind the
# other's trunk. Card 3 runs the same shape at 128; this says whether it is a size effect.
LEG_S=1100
fair256l "256_b32_l16_v6" "${V6_LOFI},${V6_TOK}" 32 16 "${COMMON_ENV[@]}"
# Does width keep paying past b32? Pair rows: width x padded tokens (b64 at 256 = 16384 rows).
LEG_S=1500 LEG_TIMEOUT=3600
fair256 "256_b64_v6" "${V6_LOFI},${V6_TOK}" 64 "${COMMON_ENV[@]}"

echo "$(stamp) === Run 8B ALLDONE ==="
