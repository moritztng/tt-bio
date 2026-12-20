#!/usr/bin/env bash
# Detached waiter + Phase 2 Stage 2 runner for rfn-bh-t1-or on qb2.
# Dynamically tracks windows.tsv for owner rfn-bh-t1-or (pulls forward if earlier work ends early).
#   Stage 1b: focused 6-arm screen_bh_t1_or.py (burst=8, rounds=4) checking v2_rb2 vs q0/p0q0/wrm1/xcb8_p0q0
#   Stage 2 : smoke_352, D-rfn-252 ABBA (512 b4, 256 b32, 128 b128), official grade128 (n=64/arm), check_cifs.py
set -euo pipefail

CARD="${1:-1}"
OWNER="${2:-rfn-bh-t1-or}"
BOOK_S="${3:-3600}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t1-or"
ROOT="$BASE_DIR/tree"
OUT="$BASE_DIR/out_s2_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
INP="/home/ttuser/rfn-census/inputs"
PART="p300c-dev"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT=1500
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

read_window() {
  python3 - "$OWNER" <<'PY'
import sys
from pathlib import Path
owner = sys.argv[1]
p = Path.home() / "spd" / "feed" / "windows.tsv"
if p.exists():
    for ln in p.read_text().splitlines():
        parts = ln.split("\t")
        if len(parts) >= 4 and parts[2] == owner:
            print(parts[0], parts[1], parts[3])
            raise SystemExit(0)
print("0 0 -")
PY
}

echo "$(stamp) === $OWNER waiter start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) book_s=$BOOK_S ==="
while :; do
  # Re-run add so our start pulls forward if earlier work finishes early.
  python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$BOOK_S" --note "rfn-bh-t1-or s2 v2_rb2 ABBA+grade128" >/dev/null 2>&1 || true
  read -r WIN_START WIN_END WIN_CARD <<< "$(read_window)"
  now=$(date +%s)
  if [ "$WIN_START" = "0" ]; then
    echo "$(stamp) booking missing for $OWNER; retrying in 30s"
    sleep 30
    continue
  fi
  if [ "$now" -ge "$WIN_START" ] && [ "$now" -lt "$WIN_END" ]; then
    break
  fi
  rem=$(( WIN_START - now ))
  echo "$(stamp) waiting ${rem}s for booking (${WIN_START}..${WIN_END}, card=${WIN_CARD})"
  sleep $(( rem > 60 ? 60 : (rem > 5 ? rem : 5) ))
done

exec 9>"$HOME/spd_qb2_chip${CARD}.lock"
flock -w 300 9 || { echo "$(stamp) ERROR: could not acquire chip${CARD} flock" >&2; exit 2; }
trap 'python3 "$HOME/spd/feed/book.py" rm "$OWNER" 2>/dev/null || true' EXIT

DEADLINE=$(( WIN_END - 90 ))
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === $OWNER ACTIVE on card=$CARD window=${WIN_START}..${WIN_END} deadline=$DEADLINE ==="

# Stage 1b: focused 6-arm screen with longer burst=8 for cleaner AICLK ramp.
echo "$(stamp) [stage1b] screen_bh_t1_or.py (6 arms, burst=8, rounds=4)"
if [ ! -f "$OUT/screen_v2.done" ]; then
  timeout -s INT -k 30 900 "$PY" "$ROOT/perf/rfd4/bh_t1_or/screen_bh_t1_or.py" \
    --shapes "512x4,256x32,128x128" --rounds 4 --burst 8 --out "$OUT/screen_v2.json"
  touch "$OUT/screen_v2.done"
fi

WINNER_JSON="$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps(d.get("winner") or {}))' "$OUT/screen_v2.json")"
echo "$(stamp) [stage1b] winner=$WINNER_JSON"

if [ "$WINNER_JSON" = "{}" ]; then
  # Fall back to v2_rb2 default (already +3.51%/+3.30%/+3.07% @1350 in out_c1/screen.json).
  WINNER_JSON='{"arm":"v2_rb2","kind":"or","cfg":{"rb":2,"pj_dbl":0,"xc_bfp8":0,"wr_mode":0,"zo_op":0,"pfid":4,"qfid":4,"no_pre":0}}'
  echo "$(stamp) [stage1b] falling back to v2_rb2 default: $WINNER_JSON"
fi

BASE_STR="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS; print(",".join(sorted(BH_NORMAL_LEVERS)))' "$ROOT")"
KIND="$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["kind"])' "$WINNER_JSON")"
CAND_STR="${BASE_STR},trimul_t1_or"
FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" need_s="$2" levers="$3" cfg="$4"; shift 4
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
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
  touch "$OUT/$label.done"
}

# 1. Padded/masked 352 b4 smoke (cand)
C352=(--spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair smoke_352_or 150 "$CAND_STR" "$WINNER_JSON" "${C352[@]}"

# 2. D-rfn-252 alternating single-chip ABBA: 512 b4
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 180 "$BASE_STR" ""            "${C512[@]}"
run_fair abba512_b1 180 "$CAND_STR" "$WINNER_JSON" "${C512[@]}"
run_fair abba512_b2 180 "$CAND_STR" "$WINNER_JSON" "${C512[@]}"
run_fair abba512_a2 180 "$BASE_STR" ""            "${C512[@]}"

# 3. D-rfn-252 alternating single-chip ABBA: 256 b32 l16
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 250 "$BASE_STR" ""            "${C256[@]}"
run_fair abba256_b1 250 "$CAND_STR" "$WINNER_JSON" "${C256[@]}"
run_fair abba256_b2 250 "$CAND_STR" "$WINNER_JSON" "${C256[@]}"
run_fair abba256_a2 250 "$BASE_STR" ""            "${C256[@]}"

# 4. Official binder grade128: 128 b16 l16, n=64/arm, seeds 1000/1010/1100/1110
G128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
for s in 1000 1010 1100 1110; do
  run_fair "grade128/a-$s" 110 "$BASE_STR" ""            "${G128[@]}" --seed "$s"
  run_fair "grade128/b-$s" 110 "$CAND_STR" "$WINNER_JSON" "${G128[@]}" --seed "$s"
done

# 5. D-rfn-252 alternating single-chip ABBA: 128 b128 l64 (if room)
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 280 "$BASE_STR" ""            "${C128[@]}"
run_fair abba128_b1 280 "$CAND_STR" "$WINNER_JSON" "${C128[@]}"
run_fair abba128_b2 280 "$CAND_STR" "$WINNER_JSON" "${C128[@]}"
run_fair abba128_a2 280 "$BASE_STR" ""            "${C128[@]}"

# 6. CIF finiteness + 512 A-vs-B parity
SMOKE_DIRS=()
for d in smoke_352_or abba512_b1 abba256_b1 abba128_b1; do
  [ -d "$OUT/$d" ] && SMOKE_DIRS+=("$OUT/$d")
done
if [ "${#SMOKE_DIRS[@]}" -gt 0 ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "${SMOKE_DIRS[@]}" --out "$OUT/smoke_cifs.json" || true
fi
if [ -d "$OUT/abba512_b1" ] && [ -d "$OUT/abba512_a1" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/abba512_b1" --pair-ref "$OUT/abba512_a1" --out "$OUT/parity_512.json" || true
fi

# 7. Summary
"$PY" - "$OUT" <<'PY'
import json, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
def clk_of(r):
    v = r.get("aiclk_mhz")
    if isinstance(v, list):
        xs = [x for x in v if x]
        return statistics.median(xs) if xs else 0
    if isinstance(v, dict):
        return v.get("median") or 0
    return v or 0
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
        ca = statistics.median([clk_of(vals[k]) for k in ("a1", "a2") if clk_of(vals[k])])
        cb = statistics.median([clk_of(vals[k]) for k in ("b1", "b2") if clk_of(vals[k])])
        a1350 = a * (ca / 1350.0) if ca else a
        b1350 = b * (cb / 1350.0) if cb else b
        d_raw = a - b
        d_1350 = a1350 - b1350
        print(f"ABBA {tag}: A={a:.4f}s (@{ca:.0f}->{a1350:.4f}) B={b:.4f}s (@{cb:.0f}->{b1350:.4f}) raw={d_raw:+.4f}s ({d_raw/a*100:+.2f}%) @1350={d_1350:+.4f}s ({d_1350/a1350*100:+.2f}%)")
    else:
        print(f"ABBA {tag}: {len(vals)}/4 legs done")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
