#!/usr/bin/env bash
# Detached Phase 2 runner for rfn-bh-nontrunk-gap on qb2.
# Steps:
#   1. Card-free pytest on cand tree (TT_VISIBLE_DEVICES="")
#   2. Book card (avoiding qb2:3), refresh every 60 s so --pull catches earliest free card
#   3. parity_check.py: cond_b1 dedup + ae_fast_decoder parity & timing across 512 b4 / 256 b32 / 128 b128
#   4. Bare split.py screen on 512 b4 l4, 256 b32 l16/l32, 128 b128 l64/l128 for:
#      cond (default+cond_b1), pair (+rfd4_pair_init), aedec (+ae_fast_decoder), combo (+both)
#   5. 3-pair alternating ABBA (fair_fast.py, heads_on_card=True) comparing base_tree (BH 70) vs
#      cand_tree (+best opt-in levers) on 512 b4 l4, 256 b32 (l16 & l32), 128 b128 (l64 & l128).
set -euo pipefail

CARD="${1:-1}"
OWNER="${2:-rfn-bh-nontrunk-gap-p2}"
DUR_S="${3:-3600}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-nontrunk-gap-p2"
CAND_TREE="$BASE_DIR/cand"
BASE_TREE="$BASE_DIR/base"
OUT="$BASE_DIR/out_c${CARD}"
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

# 1. Card-free pytest on candidate tree
echo "$(stamp) [card-free] pytest"
(cd "$CAND_TREE" && PYTHONPATH="$CAND_TREE" TT_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_rfd4_bh_nontrunk_gap.py \
  tests/test_rfd4_trunk_fidelity.py \
  tests/test_rfd4_pair_init.py \
  tests/test_rfd4_hostlane.py \
  tests/test_tuning_flag_docs.py) > "$OUT/pytest.log" 2>&1 || {
    echo "$(stamp) CARD-FREE PYTEST FAILED" >&2
    cat "$OUT/pytest.log" >&2
    exit 1
  }
tail -n 5 "$OUT/pytest.log"

# 2. Wait for booking (refresh every 60 s so --pull catches earliest free card)
read -r B_START B_END < <(python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$DUR_S" --note "rfn-bh-nontrunk-gap Phase 2 screen+ABBA")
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
  read -r B_START B_END < <(python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$DUR_S" --note "rfn-bh-nontrunk-gap Phase 2 screen+ABBA")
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

# 3. Parity + microbench for cond_b1 and ae_fast_decoder
if [ ! -f "$OUT/parity.done" ]; then
  echo "$(stamp) [parity] cond_b1 + ae_fast_decoder"
  if timeout -s INT -k 60 600 env -u TT_BIO_LEVERS PYTHONPATH="$CAND_TREE" "$PY" \
      "$CAND_TREE/perf/rfd4/bh_nontrunk_gap/parity_check.py" \
      --weights "$W" --inp "$INP" --out "$OUT/parity" > "$OUT/parity.log" 2>&1; then
    tail -n 15 "$OUT/parity.log"
    touch "$OUT/parity.done"
  else
    echo "$(stamp) [FAIL] parity_check.py" >&2
    tail -n 40 "$OUT/parity.log" >&2 || true
    exit 3
  fi
fi

# 4. Bare split.py screen on cand tree
screen_case() {
  local label="$1" spec="$2" batch="$3" lw="$4" levers="$5"
  local dir="$OUT/screen_${label}"
  if [ -f "$OUT/screen_${label}.done" ]; then
    echo "$(stamp) [skip done] screen_${label}"
    return 0
  fi
  rm -rf "$dir" && mkdir -p "$dir"
  echo "$(stamp) [screen] $label spec=$spec b=$batch lw=$lw levers=${levers:-default}"
  if [ -z "$levers" ]; then
    timeout -s INT -k 60 600 env -u TT_BIO_LEVERS PYTHONPATH="$CAND_TREE" "$PY" \
      "$CAND_TREE/perf/rfd4/bh_nontrunk_gap/split.py" \
      --spec "$INP/$spec" --weights "$W" --out "$dir" --batch "$batch" --lane-width "$lw" \
      > "$dir/run.log" 2>&1 || { echo "$(stamp) [FAIL] screen_$label"; tail -n 20 "$dir/run.log"; return 1; }
  else
    timeout -s INT -k 60 600 env TT_BIO_LEVERS="$levers" PYTHONPATH="$CAND_TREE" "$PY" \
      "$CAND_TREE/perf/rfd4/bh_nontrunk_gap/split.py" \
      --spec "$INP/$spec" --weights "$W" --out "$dir" --batch "$batch" --lane-width "$lw" \
      > "$dir/run.log" 2>&1 || { echo "$(stamp) [FAIL] screen_$label"; tail -n 20 "$dir/run.log"; return 1; }
  fi
  touch "$OUT/screen_${label}.done"
  echo "$(stamp) [ok] screen_$label $(python3 -c "import json; d=json.load(open('$dir/summary.json')); print('s/d=', d['s_per_design'], 'aiclk=', d['aiclk_mhz'], 'cond=', d['incl_s_per_design'].get('cond'), 'dec=', d['incl_s_per_design'].get('decode'), 'gap=', d['gap_s_per_design'])")"
}

# Screen 512 b4 l4, 256 b32 l32, 128 b128 l128 (cond, pair, aedec, combo)
for arm in "cond:" "pair:+rfd4_pair_init" "aedec:+ae_fast_decoder" "combo:+rfd4_pair_init+ae_fast_decoder"; do
  name="${arm%%:*}"
  lev="${arm#*:}"
  screen_case "512_b4_l4_${name}"    "pdl1-512.yaml" 4   4   "$lev" || true
  screen_case "256_b32_l32_${name}"  "pdl1-256.yaml" 32  32  "$lev" || true
  screen_case "128_b128_l128_${name}" "pdl1-128.yaml" 128 128 "$lev" || true
done

# 5. Clean 3-pair alternating ABBA (fair_fast.py, heads_on_card=True)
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
    timeout -s INT -k 60 600 env -u TT_BIO_LEVERS PYTHONPATH="$tree" "$PY" \
      "$tree/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" --spec "$INP/$spec" --batch "$batch" --lane-width "$lw" --out "$dir" \
      > "$dir.log" 2>&1
  else
    timeout -s INT -k 60 600 env TT_BIO_LEVERS="$levers" PYTHONPATH="$tree" "$PY" \
      "$tree/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" --spec "$INP/$spec" --batch "$batch" --lane-width "$lw" --out "$dir" \
      > "$dir.log" 2>&1
  fi
  touch "$OUT/$label.done"
}

# Pick winning levers from screen on 256_b32_l32 and 128_b128_l128 (or default to +rfd4_pair_init+ae_fast_decoder).
WIN_LEV=$(python3 - <<PY
import json, pathlib
out = pathlib.Path("$OUT")
cands = {
    "cond": "",
    "pair": "+rfd4_pair_init",
    "aedec": "+ae_fast_decoder",
    "combo": "+rfd4_pair_init+ae_fast_decoder",
}
ae_ok = True
pp = out / "parity" / "parity.json"
if pp.exists():
    ae_ok = bool(json.loads(pp.read_text()).get("ae_ok", True))
scores = {}
for k, lev in cands.items():
    if "ae_fast_decoder" in lev and not ae_ok:
        continue
    vals = []
    for sh in ("512_b4_l4", "256_b32_l32", "128_b128_l128"):
        p = out / f"screen_{sh}_{k}" / "summary.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        clk = d.get("aiclk_mhz") or 1200
        vals.append(d["s_per_design"] * (clk / 1350.0))
    if len(vals) == 3:
        # Geometric mean of normalized @1350 s/d across the 3 G2 shapes
        gm = (vals[0] * vals[1] * vals[2]) ** (1.0 / 3.0)
        scores[k] = (gm, lev)
best = min(scores.items(), key=lambda kv: kv[1][0])[1][1] if scores else "+rfd4_pair_init"
print(best)
PY
)
echo "$(stamp) SELECTED_WIN_LEVERS=${WIN_LEV:-default}" | tee "$OUT/selected_levers.txt"

# 3-pair alternating ABBA on 512 b4 l4: base_tree (BH 70) vs cand_tree (WIN_LEV)
for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba512_${leg}" "$BASE_TREE" "" "pdl1-512.yaml" 4 4
  else
    run_fair "abba512_${leg}" "$CAND_TREE" "$WIN_LEV" "pdl1-512.yaml" 4 4
  fi
done

# 3-pair alternating ABBA on 256 b32: base_tree (l16) vs cand_tree (l32, WIN_LEV)
for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba256_${leg}" "$BASE_TREE" "" "pdl1-256.yaml" 32 16
  else
    run_fair "abba256_${leg}" "$CAND_TREE" "$WIN_LEV" "pdl1-256.yaml" 32 32
  fi
done

# 3-pair alternating ABBA on 128 b128: base_tree (l64) vs cand_tree (l128, WIN_LEV)
for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba128_${leg}" "$BASE_TREE" "" "pdl1-128.yaml" 128 64
  else
    run_fair "abba128_${leg}" "$CAND_TREE" "$WIN_LEV" "pdl1-128.yaml" 128 128
  fi
done

# Finite CIF check across all generated CIFs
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
