#!/usr/bin/env bash
# Run 8: what is left at the 128 cell after Run 7. Run 7 put V6 at 1.3558x (128 b64) and 1.3714x
# (256 b32) against its own paired base on qb1 card 2, so the 256 cell has cleared its 1.35x bar and
# only 128 is short (needs 1.45x, so +6.9% on top of V6). Two candidates are left: more width
# (256 b16 -> b32 was worth +1.8%, 128 b128 was never run) and the 14.2% whole-design host gap,
# which gap_diag decomposes. The T1/T2 kernel knobs are closed by Run 6 and are not re-probed.
# The 256 legs moved to Run 8B on qb1 card 1 (run8b_qb1.sh), which sat idle until 20:01Z, so this
# window spends all 150 min on the open cell.
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out8}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r8"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
# The booking board is advisory: a fleet row can hold a chip it did not book, and the default 120 s
# lease wait killed two Grade 1 attempts. Wait the holder out instead of losing the leg.
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-9000}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 180 ))}"
LEG_S="${LEG_S:-700}"  # plus up to TT_BIO_LEASE_TIMEOUT of lease wait inside the leg
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === Run 8 start host=$(hostname) card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo synced) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
# bxf-rfd4 measured these two as +3.6% on top of V6 at 336 tokens on a Blackhole Galaxy. 128 and 256
# are tile-aligned, so trimul_t1_fgmask (a padded-T1 lever) should be a no-op here and trimul_t1_stats
# is the only one with a mechanism; this leg says which, whole-design.
V6_FG="${V6_LOFI},${V6_TOK},+trimul_t1_fgmask,+trimul_t1_stats"
# bxf-rfd4: trimul_t1_stats2 is +1.0% on this branch at 336 (and -2.5% on main, whose fused LayerNorm
# differs), digest-moving and ungraded. Kept only at >= 1% here, and then graded inside the fg stack.
V6_FGS2="${V6_FG},+trimul_t1_stats2"

PART="${PART:-p150a-dev}"
FAIR128=(--spec "$SPEC128" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)
FAIR256=(--spec "$SPEC256" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1"; shift
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$LEG_S"; then echo "$(stamp) [skip window] $label, $(( DEADLINE - $(date +%s) ))s left"; return 0; fi
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 2400 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@" \
    && touch "$OUT/$label.done" || echo "$(stamp) [fair] $label WARN rc=$?"
}

# Run 7's `|| echo WARN rc=$?` fired with rc=0 whenever `room` was false, which reads as a failed
# diagnostic instead of a skipped one. Say skip and failure apart.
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

# Every ratio Run 8 reports is measured on one card, so each comparison carries its own on-card
# reference: the width legs need 128 b64 / 256 b16 beside them and the speedups need the Dec 2 main
# base. Run 7's card-2 numbers are never reused as a denominator for a card-3 leg.
#
# The 336-token levers (fg = trimul_t1_fgmask + trimul_t1_stats, s2 = + trimul_t1_stats2) are priced
# A B C A: V6, V6+fg, V6+fg+s2, V6 again, back to back, so clock or host drift between the first and
# last V6 shows up as a bracket instead of as a lever. 336 pads to 352 and 128/256 do not pad at all,
# so a lever flat here is gated by padded width rather than shipped everywhere.
fair128() { local label="$1" levers="$2" b="$3"; shift 3
  run_fair "$label" "$@" TT_BIO_LEVERS="$levers" \
    -- "${FAIR128[@]}" --batch "$b" --lane-width "$b" --heads-on-card --out "$OUT/fair_$label"; }
fair256() { local label="$1" levers="$2" b="$3"; shift 3
  run_fair "$label" "$@" TT_BIO_LEVERS="$levers" \
    -- "${FAIR256[@]}" --batch "$b" --lane-width "$b" --heads-on-card --out "$OUT/fair_$label"; }
# `--lane-width` below `--batch` is what puts engine.design() on the interleaved-lane path.
fair128l() { local label="$1" levers="$2" b="$3" lane="$4"; shift 4
  run_fair "$label" "$@" TT_BIO_LEVERS="$levers" \
    -- "${FAIR128[@]}" --batch "$b" --lane-width "$lane" --out "$OUT/fair_$label"; }
# Heads on the host, no lanes: the control that separates the lane path from the heads' location.
fair128_hh() { local label="$1" levers="$2" b="$3"; shift 3
  run_fair "$label" "$@" TT_BIO_LEVERS="$levers" \
    -- "${FAIR128[@]}" --batch "$b" --lane-width "$b" --out "$OUT/fair_$label"; }

fair128 "128_b64_v6"    "${V6_LOFI},${V6_TOK}" 64 "${COMMON_ENV[@]}"
fair128 "128_b64_v6fg"  "${V6_FG}" 64 "${COMMON_ENV[@]}"
fair128 "128_b64_v6fgs2" "${V6_FGS2}" 64 "${COMMON_ENV[@]}"
fair128 "128_b64_v6_r2" "${V6_LOFI},${V6_TOK}" 64 "${COMMON_ENV[@]}"
run_fair "128_b32_base" -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"
# Interleaved lanes are the one untried attack on the 9.25 s (14.2%) host gap: `sampler.run_lanes`
# prepares one lane's next call while the card runs another, so the host half of a step hides behind
# the other lane's trunk. engine.design() takes that path whenever lane_width < batch with
# rng=per_design. The 620-token WH reading (no gain) was on a card busy 82.2 of 87.2 s; at 128 the
# card idles, which is exactly the regime the lane path is for. Heads run on the host there by
# construction (they are the hidden `complete` stage), so `128_b64_v6_hh` is its control.
LEG_S=1100
fair128l "128_b128_l64_v6" "${V6_LOFI},${V6_TOK}" 128 64 "${COMMON_ENV[@]}"
# Width is the other untested mechanism at 128: it paid +1.8% going 256 b16 -> b32 in Run 7, and
# 128 b128 holds the same pair-tensor footprint as the 256 b32 leg that ran clean.
fair128 "128_b128_v6" "${V6_LOFI},${V6_TOK}" 128 "${COMMON_ENV[@]}"
# The host gap is now the largest single item at 128 (9.25 s, 14.2% of a b64 batch).
LEG_S=700
run_gap "gap_128_b64" --spec "$SPEC128" --weights "$W" --batch 64 --levers "${V6_LOFI},${V6_TOK}" \
  --heads-on-card --out "$OUT/gap_128_b64_eager.json"
# Control for the lane leg: same stack and width, heads on the host, no lanes. The lane leg differs
# from `128_b64_v6` in two things at once (lanes, heads location); this one isolates the second.
fair128_hh "128_b64_v6_hh" "${V6_LOFI},${V6_TOK}" 64 "${COMMON_ENV[@]}"
# Landing question: the graded stack forces six T1/T2 knobs by env (COMMON_ENV), which are module
# globals in the shared trimul_tail.py. If the levers alone read the same, the Blackhole flip is a
# lever-set change in rfd4/trunk.py only and no shared kernel default moves.
fair128 "128_b64_v6_noenv" "${V6_LOFI},${V6_TOK}" 64
# If b128 wins on width, where is the knee: b96 is the rung between it and b64.
fair128 "128_b96_v6" "${V6_LOFI},${V6_TOK}" 96 "${COMMON_ENV[@]}"
# A second lane shape, only if the window still holds: three lanes of 64 amortise the host tail
# further, at the cost of a longer batch.
LEG_S=1500
fair128l "128_b192_l64_v6" "${V6_LOFI},${V6_TOK}" 192 64 "${COMMON_ENV[@]}"

echo "$(stamp) === Run 8 ALLDONE ==="
