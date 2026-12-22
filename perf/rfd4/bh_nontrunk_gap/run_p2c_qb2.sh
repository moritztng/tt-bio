#!/usr/bin/env bash
# Detached Phase 2c runner for rfn-bh-nontrunk-gap on qb2.
# Runs clean >=1200 MHz 3-pair alternating ABBA (fair_fast.py, heads_on_card=True)
# comparing base_tree (8da823ce19, BH 70, l4/l16/l64) vs cand_tree (faaf2804fe, cond_b1 dedup, l4/l32/l128),
# plus isolated attribution legs for +ae_fast_decoder (512/256/128) and +rfd4_pair_init (512/256).
set -euo pipefail

CARD="${1:-0}"
OWNER="${2:-rfn-bh-nontrunk-gap-p2c}"
DUR_S="${3:-4800}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-nontrunk-gap-p2"
CAND_TREE="$BASE_DIR/cand"
BASE_TREE="$BASE_DIR/base"
OUT="$BASE_DIR/out_p2c_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
INP="/home/ttuser/rfn-census/inputs"
PART="p300c-dev"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

if [ -f "$HOME/.coworker/state/cardblock-qb2-${CARD}" ]; then
  echo "$(stamp) REFUSING blocked card: cardblock-qb2-${CARD}" >&2
  exit 75
fi

echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD cand=$(cat "$CAND_TREE/TREE_SHA" 2>/dev/null || echo ?) base=$(cat "$BASE_TREE/TREE_SHA" 2>/dev/null || echo ?) ==="

# Wait for booking (refresh every 60 s so --pull catches earliest free card)
read -r B_START B_END < <(python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$DUR_S" --note "rfn-bh-nontrunk-gap Phase 2c ABBA + aedec/pair confirm")
echo "$(stamp) booked card=$CARD start=$B_START ($(date -u -d "@$B_START" +%H:%M:%SZ)) end=$B_END ($(date -u -d "@$B_END" +%H:%M:%SZ))"

trap 'rc=$?; echo "$rc" > "$OUT/run.exit"; python3 "$HOME/spd/feed/book.py" rm "$OWNER" 2>/dev/null || true; echo "$(stamp) === $OWNER exit rc=$rc ==="' EXIT

while true; do
  NOW=$(date +%s)
  if [ "$NOW" -ge "$B_START" ]; then
    break
  fi
  WAIT=$((B_START - NOW))
  if [ "$WAIT" -gt 60 ]; then WAIT=60; fi
  sleep "$WAIT"
  read -r B_START B_END < <(python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$DUR_S" --note "rfn-bh-nontrunk-gap Phase 2c ABBA + aedec/pair confirm")
  echo "$(stamp) wait-refresh start=$B_START ($(date -u -d "@$B_START" +%H:%M:%SZ))"
done

export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export TT_METAL_WATCHER_DISABLE=1
export TT_BIO_LEASE_TIMEOUT=1500

exec 9>"$HOME/spd_qb2_chip${CARD}.lock"
flock -w 600 9 || { echo "$(stamp) ERROR: could not acquire chip${CARD} flock" >&2; exit 2; }
echo "$(stamp) acquired flock chip${CARD}"

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)

run_fair() {
  local label="$1" tree="$2" levers="$3" spec="$4" batch="$5" lw="$6"
  local dir="$OUT/$label"
  if [ -f "$OUT/$label.done" ]; then
    echo "$(stamp) [skip done] $label"
    return 0
  fi
  rm -rf "$dir" && mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [fair] $label tree=$(basename "$tree") levers=${levers:-default} $spec b=$batch lw=$lw"
  if [ -z "$levers" ]; then
    timeout -s INT -k 60 600 env -u TT_BIO_LEVERS PYTHONPATH="$tree:$tree/perf" "$PY" \
      "$tree/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" --spec "$INP/$spec" --batch "$batch" --lane-width "$lw" --out "$dir" \
      > "$dir.log" 2>&1
  else
    timeout -s INT -k 60 600 env TT_BIO_LEVERS="$levers" PYTHONPATH="$tree:$tree/perf" "$PY" \
      "$tree/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" --spec "$INP/$spec" --batch "$batch" --lane-width "$lw" --out "$dir" \
      > "$dir.log" 2>&1
  fi
  touch "$OUT/$label.done"
  python3 - "$label" "$dir/runs.jsonl" <<'PY'
import json, pathlib, sys
label, p = sys.argv[1], pathlib.Path(sys.argv[2])
if not p.exists():
    print(f"[warn] {label} missing runs.jsonl")
    sys.exit(0)
warm = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
warm = [r for r in warm if r.get("kind") == "warm" and r.get("phase") == "measure"]
if not warm:
    print(f"[warn] {label} no measure line")
    sys.exit(0)
r = warm[-1]
clk = r.get("aiclk_mhz")
ds = r.get("design_s")
b = r.get("batch")
sd = ds / b if (ds is not None and b) else None
print(f"[ok] {label} design_s={ds} s/d={sd:.4f} aiclk={clk} min={r.get('aiclk_min_mhz')} dig={r.get('digest','')[:12]}", flush=True)
PY
}

# 1. 3-pair alternating ABBA on 512 b4 l4: base_tree (BH 70) vs cand_tree (cond_b1 dedup)
for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba512_${leg}" "$BASE_TREE" "" "pdl1-512.yaml" 4 4
  else
    run_fair "abba512_${leg}" "$CAND_TREE" "" "pdl1-512.yaml" 4 4
  fi
done

# 2. 3-pair alternating ABBA on 256 b32: base_tree (l16) vs cand_tree (l32, cond_b1 dedup)
for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba256_${leg}" "$BASE_TREE" "" "pdl1-256.yaml" 32 16
  else
    run_fair "abba256_${leg}" "$CAND_TREE" "" "pdl1-256.yaml" 32 32
  fi
done

# 3. 3-pair alternating ABBA on 128 b128: base_tree (l64) vs cand_tree (l128, cond_b1 dedup)
for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba128_${leg}" "$BASE_TREE" "" "pdl1-128.yaml" 128 64
  else
    run_fair "abba128_${leg}" "$CAND_TREE" "" "pdl1-128.yaml" 128 128
  fi
done

# 4. Isolated single-leg attribution at live clock for +ae_fast_decoder and +rfd4_pair_init
run_fair "aedec512_b1" "$CAND_TREE" "+ae_fast_decoder" "pdl1-512.yaml" 4 4 || true
run_fair "aedec256_b1" "$CAND_TREE" "+ae_fast_decoder" "pdl1-256.yaml" 32 32 || true
run_fair "aedec128_b1" "$CAND_TREE" "+ae_fast_decoder" "pdl1-128.yaml" 128 128 || true
run_fair "pair512_b1"  "$CAND_TREE" "+rfd4_pair_init"  "pdl1-512.yaml" 4 4 || true
run_fair "pair256_b1"  "$CAND_TREE" "+rfd4_pair_init"  "pdl1-256.yaml" 32 32 || true

# 5. Finite CIF check across all generated CIFs
python3 - <<PY | tee "$OUT/cif_check.txt"
import math, pathlib
out = pathlib.Path("$OUT")
cifs = [p for p in out.rglob("*.cif") if "inputs" not in p.parts]
bad = 0
atoms = 0
for p in cifs:
    for line in p.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM ", "HETATM ")):
            atoms += 1
            parts = line.split()
            for tok in parts[10:13]:
                try:
                    v = float(tok)
                    if not math.isfinite(v):
                        bad += 1
                except ValueError:
                    pass
print(f"CIFS={len(cifs)} ATOMS={atoms} NON_FINITE={bad}")
assert bad == 0, f"{bad} non-finite coords"
PY

echo "$(stamp) ALL_DONE" > "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
