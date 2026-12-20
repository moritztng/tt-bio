#!/usr/bin/env bash
# Detached waiter + Phase 2 runner for rfn-bh-t1-or on qb2 card 1.
#   Stage 1: screen_bh_t1_or.py (parity + interleaved 512x4/256x32/128x128 timing + AICLK)
#   Stage 2: D-rfn-252 alternating single-chip ABBA at 512 b4 and 256 b32 (winning Stage 1 arm)
set -euo pipefail

CARD="${1:-1}"
WIN_START="${2:-1797799288}"
WIN_END="${3:-1797802288}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t1-or"
ROOT="$BASE_DIR/tree"
OUT="$BASE_DIR/out_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
INP="/home/ttuser/rfn-census/inputs"
PART="p300c-dev"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-t1-or-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT=1500
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
DEADLINE=$(( WIN_END - 90 ))
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }

echo "$(stamp) === rfn-bh-t1-or waiter start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) window=${WIN_START}..${WIN_END} ==="
while :; do
  now=$(date +%s)
  if [ "$now" -ge "$WIN_START" ]; then break; fi
  rem=$(( WIN_START - now ))
  echo "$(stamp) waiting ${rem}s for booking start (${WIN_START}..${WIN_END})"
  sleep $(( rem > 60 ? 60 : rem ))
done

exec 9>"$HOME/spd_qb2_chip${CARD}.lock"
flock -w 300 9 || { echo "$(stamp) ERROR: could not acquire chip${CARD} flock" >&2; exit 2; }
trap 'python3 "$HOME/spd/feed/book.py" rm rfn-bh-t1-or 2>/dev/null || true' EXIT

echo "$(stamp) === rfn-bh-t1-or ACTIVE on card=$CARD window=${WIN_START}..${WIN_END} deadline=$DEADLINE ==="

# Stage 1: standalone parity + interleaved timing screen across 3 BH shapes
echo "$(stamp) [stage1] screen_bh_t1_or.py"
timeout -s INT -k 30 900 "$PY" "$ROOT/perf/rfd4/bh_t1_or/screen_bh_t1_or.py" \
  --shapes "512x4,256x32,128x128" --rounds 5 --out "$OUT/screen.json"

# Inspect winner from Stage 1
WINNER_JSON="$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps(d.get("winner") or {}))' "$OUT/screen.json")"
echo "$(stamp) [stage1] winner=$WINNER_JSON"

if [ "$WINNER_JSON" = "{}" ]; then
  echo "$(stamp) [stage2] No arm cleared Stage 1 gate; skipping ABBA."
  touch "$OUT/ALL_DONE"
  echo "$(stamp) === rfn-bh-t1-or ALL_DONE (no winner) ==="
  exit 0
fi

# Build exact BH_NORMAL_LEVERS string + candidate lever string
BASE_STR="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS; print(",".join(sorted(BH_NORMAL_LEVERS)))' "$ROOT")"
KIND="$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["kind"])' "$WINNER_JSON")"
if [ "$KIND" = "or" ]; then
  CAND_STR="${BASE_STR},trimul_t1_or"
else
  CAND_STR="${BASE_STR},trimul_t1_stats"
fi
FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" need_s="$2" levers="$3" cfg="$4"; shift 4
  if ! room "$need_s"; then
    echo "$(stamp) [skip window] $label ($(( DEADLINE - $(date +%s) ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  rm -rf "$dir" && mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [fair] $label kind=$KIND"
  if [ -n "$cfg" ]; then
    timeout -s INT -k 60 900 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_t1_or/fair_or.py" \
      --or-cfg "$cfg" "${FAIR_BASE[@]}" "$@" --out "$dir"
  else
    timeout -s INT -k 60 900 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" "$@" --out "$dir"
  fi
}

# Stage 2: D-rfn-252 alternating single-chip ABBA at 512 b4 and 256 b32 (and 128 b128 if room)
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 200 "$BASE_STR" ""            "${C512[@]}"
run_fair abba512_b1 200 "$CAND_STR" "$WINNER_JSON" "${C512[@]}"
run_fair abba512_b2 200 "$CAND_STR" "$WINNER_JSON" "${C512[@]}"
run_fair abba512_a2 200 "$BASE_STR" ""            "${C512[@]}"

C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 280 "$BASE_STR" ""            "${C256[@]}"
run_fair abba256_b1 280 "$CAND_STR" "$WINNER_JSON" "${C256[@]}"
run_fair abba256_b2 280 "$CAND_STR" "$WINNER_JSON" "${C256[@]}"
run_fair abba256_a2 280 "$BASE_STR" ""            "${C256[@]}"

C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 300 "$BASE_STR" ""            "${C128[@]}"
run_fair abba128_b1 300 "$CAND_STR" "$WINNER_JSON" "${C128[@]}"
run_fair abba128_b2 300 "$CAND_STR" "$WINNER_JSON" "${C128[@]}"
run_fair abba128_a2 300 "$BASE_STR" ""            "${C128[@]}"

# Summarize ABBA results
"$PY" - "$OUT" <<'PY'
import json, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
for tag in ("512", "256", "128"):
    vals = {}
    for leg in ("a1", "b1", "b2", "a2"):
        p = out / f"abba{tag}_{leg}" / "runs.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        w = [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]
        if w:
            vals[leg] = w[0]
    if len(vals) == 4:
        a = statistics.mean([vals["a1"]["design_s"], vals["a2"]["design_s"]])
        b = statistics.mean([vals["b1"]["design_s"], vals["b2"]["design_s"]])
        ca = statistics.median([c for k in ("a1", "a2") for c in (vals[k].get("aiclk_mhz") if isinstance(vals[k].get("aiclk_mhz"), list) else [vals[k].get("aiclk_mhz") or 0]) if c])
        cb = statistics.median([c for k in ("b1", "b2") for c in (vals[k].get("aiclk_mhz") if isinstance(vals[k].get("aiclk_mhz"), list) else [vals[k].get("aiclk_mhz") or 0]) if c])
        a1350 = a * (ca / 1350.0) if ca else a
        b1350 = b * (cb / 1350.0) if cb else b
        print(f"ABBA {tag}: A={a:.4f}s (@{ca:.0f}->{a1350:.4f}) B={b:.4f}s (@{cb:.0f}->{b1350:.4f}) d={a1350-b1350:+.4f}s ({(a1350-b1350)/a1350*100:+.2f}%)")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === rfn-bh-t1-or ALL_DONE ==="
