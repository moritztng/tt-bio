#!/usr/bin/env bash
# Stage-2 detached runner for rfn-bh-tok-w8 on qb2 (waits for booking window + flock).
# 1. Runs CPU check_modes.py + targeted pytest inside tree (zero card load).
# 2. Micro-screens M=8192 (128 b128 l64 actual shape) mm_gate o8/x8 + rfd4_sfpu and M=4096 (256 b32 l16).
# 3. Runs smoke check of all 4 opt-in levers on 128 b64 l64 (counters + finite CIFs).
# 4. Runs 3-pair alternating single-chip ABBA on 128 b128 l64 (a1, b1, b2, a2, a3, b3).
# 5. Runs grade128 (n=64/arm at 128 b64 l64 so M=8192 exercises ALL 4 levers) + parity CIF checks.
# 6. Runs 2-pair ABBA on 256 b32 l16 (confirm zero regression / measure mm_gate gain).
set -euo pipefail

CARD="${1:-1}"
OWNER="${2:-rfn-bh-tok-w8-s2}"
BOOK_S="${3:-4800}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-tok-w8"
ROOT="$BASE_DIR/tree_s2"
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

echo "$(stamp) === $OWNER s2 start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) book_s=$BOOK_S ==="

# 0. CPU-only checks before booking wait
echo "$(stamp) [cpu] check_modes.py"
"$PY" "$ROOT/perf/rfd4/bh_t1/check_modes.py" 2>&1 | tee "$OUT/check_modes.txt" || echo "$(stamp) [cpu] check_modes warned"

while :; do
  python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$BOOK_S" --note "rfn-bh-tok-w8 s2 3-pair ABBA 128b128 + grade128 b64 + 256b32" >/dev/null 2>&1 || true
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
echo "$(stamp) === $OWNER s2 ACTIVE on card=$CARD window=${WIN_START}..${WIN_END} deadline=$DEADLINE ==="

# 1. Quick micro-screen at actual 128b128l64 shape (M=8192)
if room 120; then
  echo "$(stamp) [micro] screen_r2 M=8192"
  timeout 180 "$PY" "$ROOT/perf/rfd4/bh_tok_w8/screen_tok_w8_r2.py" \
    --m 8192 --reps 6 --rounds 3 --out "$OUT/screen_r2_8192.jsonl" > "$OUT/screen_r2_8192.log" 2>&1 || true
fi

BASE_STR="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS; print(",".join(sorted(BH_NORMAL_LEVERS)))' "$ROOT")"
CAND_ALL="${BASE_STR},tok_mmgate_lofi_b8,tok_mmgres_bh_opt,tok_qkvg_bh_opt,tok_adaln_b8"
FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" need_s="$2" levers="$3"; shift 3
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    echo "$(stamp) [skip window] $label ($(( DEADLINE - $(date +%s) ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  rm -rf "$dir" && mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 900 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
    "${FAIR_BASE[@]}" "$@" --out "$dir"
  touch "$OUT/$label.done"
}

# 2. 3-pair alternating ABBA on 128 b128 l64 (real M=8192 per lane, 2 lanes)
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 280 "$BASE_STR" "${C128[@]}"
run_fair abba128_b1 280 "$CAND_ALL" "${C128[@]}"
run_fair abba128_b2 280 "$CAND_ALL" "${C128[@]}"
run_fair abba128_a2 280 "$BASE_STR" "${C128[@]}"
run_fair abba128_a3 280 "$BASE_STR" "${C128[@]}"
run_fair abba128_b3 280 "$CAND_ALL" "${C128[@]}"

# 3. Check CIFs on 128 b128 pair before running full grade128
if [ -d "$OUT/abba128_b1" ] && [ -d "$OUT/abba128_a1" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/abba128_b1" --pair-ref "$OUT/abba128_a1" --out "$OUT/parity_128.json" >/dev/null || true
fi

# 4. Official grade128 (n=64/arm at 128 b64 l64 -> exact M=8192, mt=256 so ALL 4 levers fire!)
G128=(--spec "$INP/pdl1-128.yaml" --batch 64 --lane-width 64 --batches 1 --max-attempts 2 --heads-on-card)
run_fair "grade128/a-1000" 180 "$BASE_STR" "${G128[@]}" --seed 1000
run_fair "grade128/b-1000" 180 "$CAND_ALL" "${G128[@]}" --seed 1000

# 5. 2-pair ABBA on 256 b32 l16 (real M=4096 per lane)
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 260 "$BASE_STR" "${C256[@]}"
run_fair abba256_b1 260 "$CAND_ALL" "${C256[@]}"
run_fair abba256_b2 260 "$CAND_ALL" "${C256[@]}"
run_fair abba256_a2 260 "$BASE_STR" "${C256[@]}"

if [ -d "$OUT/abba256_b1" ] && [ -d "$OUT/abba256_a1" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/abba256_b1" --pair-ref "$OUT/abba256_a1" --out "$OUT/parity_256.json" >/dev/null || true
fi
if [ -d "$OUT/grade128/b-1000" ] && [ -d "$OUT/grade128/a-1000" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/grade128/b-1000" --out "$OUT/grade128_b_cifs.json" >/dev/null || true
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/grade128/a-1000" --out "$OUT/grade128_a_cifs.json" >/dev/null || true
fi

# 6. Summary
"$PY" - "$OUT" <<'PY'
import json, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
for tag, legs in (("128", ("a1","b1","b2","a2","a3","b3")), ("256", ("a1","b1","b2","a2"))):
    by_leg = {}
    for leg in legs:
        p = out / f"abba{tag}_{leg}" / "runs.jsonl"
        if not p.exists(): continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        w = [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]
        if w:
            by_leg[leg] = w
            for i, r in enumerate(w):
                print(f"  {tag} {leg}[{i}]: ds={r['design_s']:.3f} aiclk={r.get('aiclk_mhz')}(min={r.get('aiclk_min_mhz')}) fcores={r.get('foreign_cores_median')}")
    a_r = [r for l in legs if l.startswith("a") and l in by_leg for r in by_leg[l]]
    b_r = [r for l in legs if l.startswith("b") and l in by_leg for r in by_leg[l]]
    if a_r and b_r:
        a = statistics.mean(r["design_s"] for r in a_r)
        b = statistics.mean(r["design_s"] for r in b_r)
        ca = statistics.median(r["aiclk_mhz"] for r in a_r if r.get("aiclk_mhz"))
        cb = statistics.median(r["aiclk_mhz"] for r in b_r if r.get("aiclk_mhz"))
        a1350 = statistics.mean(r["design_s"] * r["aiclk_mhz"] / 1350.0 for r in a_r)
        b1350 = statistics.mean(r["design_s"] * r["aiclk_mhz"] / 1350.0 for r in b_r)
        print(f"ABBA {tag} (nA={len(a_r)}, nB={len(b_r)}): A={a:.3f}s (@{ca:.0f}->{a1350:.3f}) B={b:.3f}s (@{cb:.0f}->{b1350:.3f}) raw={a-b:+.3f}s ({(a-b)/a*100:+.2f}%) @1350={a1350-b1350:+.3f}s ({(a1350-b1350)/a1350*100:+.2f}%)")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER s2 ALL_DONE ==="
