#!/usr/bin/env bash
# Detached Phase 3 runner for rfn-bh-bres-t2-fuse on qb2.
# Tests opt-in BH-only lever `trimul_bres_t2_fuse` on top of BH_NORMAL_LEVERS.
# Order: grade128 (n=64/arm) FIRST (fail-fast on BASE_OK), then 3-pair alternating
# D-rfn-252 ABBA (a1, b1, b2, a2, a3, b3) on 256 b32 l16 and 128 b128 l64, then CIF checks.
set -euo pipefail

CARD="${1:-3}"
OWNER="${2:-rfn-bh-bres-t2-fuse-p3}"
BOOK_S="${3:-5400}"
OUT_TAG="${4:-p3}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-bres-t2-fuse"
ROOT="$BASE_DIR/tree"
OUT="$BASE_DIR/out_${OUT_TAG}_c${CARD}"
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

echo "$(stamp) === $OWNER p3 waiter start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) book_s=$BOOK_S ==="
while :; do
  python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$BOOK_S" --note "rfn-bh-bres-t2-fuse p3 grade128 n=64 + 3-pair ABBA 256/128" >/dev/null 2>&1 || true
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
echo "$(stamp) === $OWNER p3 ACTIVE on card=$CARD window=${WIN_START}..${WIN_END} deadline=$DEADLINE ==="

BASE_STR="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS; print(",".join(sorted(BH_NORMAL_LEVERS)))' "$ROOT")"
CAND_STR="${BASE_STR},trimul_bres_t2_fuse"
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

# 1. Official binder grade128: 128 b16 l16, n=64/arm, fail-fast on a-1000 collapse
G128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
run_fair "grade128/a-1000" 150 "$BASE_STR" "${G128[@]}" --seed 1000
BASE_OK=0
if [ -d "$OUT/grade128/a-1000" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/grade128/a-1000" --out "$OUT/grade128_a1000_check.json" >/dev/null || true
  BASE_OK="$("$PY" - "$OUT/grade128_a1000_check.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print(0)
    raise SystemExit(0)
j = json.loads(p.read_text())
c = j["checks"][0]
bad = c.get("ca_bond_outliers", 9999)
rg = c.get("rg_median", 0.0)
print(f"grade128/a-1000 check: n={c.get('n_cifs')} outliers={bad} rg_med={rg}", file=sys.stderr)
print(1 if (bad <= 100 and rg >= 8.0) else 0)
PY
)"
fi
echo "$(stamp) grade128/a-1000 BASE_OK=$BASE_OK"
if [ "$BASE_OK" = "1" ]; then
  run_fair "grade128/b-1000" 150 "$CAND_STR" "${G128[@]}" --seed 1000
  for s in 1010 1100 1110; do
    run_fair "grade128/a-$s" 150 "$BASE_STR" "${G128[@]}" --seed "$s"
    run_fair "grade128/b-$s" 150 "$CAND_STR" "${G128[@]}" --seed "$s"
  done
else
  echo "$(stamp) FAIL_FAST_BASE_COLLAPSE: skipping remaining grade128 legs"
  touch "$OUT/FAIL_FAST_BASE_COLLAPSE"
fi

# 2. 3-pair alternating D-rfn-252 ABBA: 256 b32 l16
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 260 "$BASE_STR" "${C256[@]}"
run_fair abba256_b1 260 "$CAND_STR" "${C256[@]}"
run_fair abba256_b2 260 "$CAND_STR" "${C256[@]}"
run_fair abba256_a2 260 "$BASE_STR" "${C256[@]}"
run_fair abba256_a3 260 "$BASE_STR" "${C256[@]}"
run_fair abba256_b3 260 "$CAND_STR" "${C256[@]}"

# 3. 3-pair alternating D-rfn-252 ABBA: 128 b128 l64
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 280 "$BASE_STR" "${C128[@]}"
run_fair abba128_b1 280 "$CAND_STR" "${C128[@]}"
run_fair abba128_b2 280 "$CAND_STR" "${C128[@]}"
run_fair abba128_a2 280 "$BASE_STR" "${C128[@]}"
run_fair abba128_a3 280 "$BASE_STR" "${C128[@]}"
run_fair abba128_b3 280 "$CAND_STR" "${C128[@]}"

# 4. CIF checks
for tag in 256 128; do
  if [ -d "$OUT/abba${tag}_b1" ] && [ -d "$OUT/abba${tag}_a1" ]; then
    "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/abba${tag}_b1" --pair-ref "$OUT/abba${tag}_a1" --out "$OUT/parity_${tag}.json" >/dev/null || true
  fi
done
if [ -d "$OUT/grade128/b-1000" ] && [ -d "$OUT/grade128/a-1000" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/grade128/b-1000" "$OUT/grade128/b-1010" "$OUT/grade128/b-1100" "$OUT/grade128/b-1110" --out "$OUT/grade128_b_cifs.json" >/dev/null || true
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/grade128/a-1000" "$OUT/grade128/a-1010" "$OUT/grade128/a-1100" "$OUT/grade128/a-1110" --out "$OUT/grade128_a_cifs.json" >/dev/null || true
  rm -rf "$OUT/grade128_pool"
  mkdir -p "$OUT/grade128_pool/a" "$OUT/grade128_pool/b" "$OUT/grade_out/whole" "$OUT/grade_out/chain_b"
  for arm in a b; do
    for s in 1000 1010 1100 1110; do
      d="$OUT/grade128/${arm}-${s}/b16/compile-s${s}"
      if [ -d "$d" ]; then
        for f in "$d"/*.cif; do
          ln -sf "$f" "$OUT/grade128_pool/${arm}/${arm}_s${s}_$(basename "$f")"
        done
      fi
    done
  done
  "$PY" "$ROOT/perf/rfd4/quality.py" grade --feature binder \
    --tt "$OUT/grade128_pool/b" --ref "$OUT/grade128_pool/a" \
    --allow-no-oracle --allow-no-floor --allow-unbound \
    --label "trimul_bres_t2_fuse" --out "$OUT/grade_out/whole/QUALITY.json" || true
  "$PY" "$ROOT/perf/rfd4/quality.py" grade --feature binder \
    --tt "$OUT/grade128_pool/b" --ref "$OUT/grade128_pool/a" \
    --chain B --allow-no-oracle --allow-no-floor --allow-unbound \
    --label "trimul_bres_t2_fuse" --out "$OUT/grade_out/chain_b/QUALITY.json" || true
fi

# 5. Summary
"$PY" - "$OUT" <<'PY'
import json, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
for tag in ("256", "128"):
    by_leg = {}
    for leg in ("a1", "b1", "b2", "a2", "a3", "b3"):
        p = out / f"abba{tag}_{leg}" / "runs.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        w = [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]
        if w:
            by_leg[leg] = w
            for i, r in enumerate(w):
                print(f"  {tag} {leg}[{i}]: ds={r['design_s']:.3f} aiclk={r.get('aiclk_mhz')}(min={r.get('aiclk_min_mhz')}) fcores={r.get('foreign_cores_median')}")
    a_legs = [l for l in ("a1", "a2", "a3") if l in by_leg]
    b_legs = [l for l in ("b1", "b2", "b3") if l in by_leg]
    if a_legs and b_legs:
        a_r = [r for l in a_legs for r in by_leg[l]]
        b_r = [r for l in b_legs for r in by_leg[l]]
        a = statistics.mean(r["design_s"] for r in a_r)
        b = statistics.mean(r["design_s"] for r in b_r)
        ca = statistics.median(r["aiclk_mhz"] for r in a_r if r.get("aiclk_mhz"))
        cb = statistics.median(r["aiclk_mhz"] for r in b_r if r.get("aiclk_mhz"))
        a1350 = statistics.mean(r["design_s"] * r["aiclk_mhz"] / 1350.0 for r in a_r)
        b1350 = statistics.mean(r["design_s"] * r["aiclk_mhz"] / 1350.0 for r in b_r)
        d_raw = a - b
        d_1350 = a1350 - b1350
        print(f"ABBA {tag} (nA={len(a_r)}, nB={len(b_r)}): A={a:.3f}s (@{ca:.0f}->{a1350:.3f}) B={b:.3f}s (@{cb:.0f}->{b1350:.3f}) raw={d_raw:+.3f}s ({d_raw/a*100:+.2f}%) @1350={d_1350:+.3f}s ({d_1350/a1350*100:+.2f}%)")
    else:
        print(f"ABBA {tag}: {len(a_legs)} A / {len(b_legs)} B legs done")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER p3 ALL_DONE ==="
