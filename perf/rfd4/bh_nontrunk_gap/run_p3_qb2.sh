#!/usr/bin/env bash
# Detached Phase 3 waiter + runner for rfn-bh-nontrunk-gap on qb2:0.
# Runs on a single opt-in-only tree (default levers unset == unmodified BH 70 base;
# candidate levers = +cond_b1,+ae_fast_decoder,+rfd4_pair_init).
#
# Order:
# 1. Official grade128 (pdl1-128.yaml, b=16, lw=16, n=64/arm, seeds 1000/1010/1100/1110),
#    fail-fast on a-1000 collapse, followed by quality.py grade --feature binder (whole + chain B).
# 2. Clean >=1200 MHz 3-pair alternating ABBA (a1, b1, b2, a2, a3, b3):
#    - 512 b4:  A=default lw=4   vs B=+cond_b1,+ae_fast_decoder,+rfd4_pair_init lw=4
#    - 256 b32: A=default lw=16  vs B=+cond_b1,+ae_fast_decoder,+rfd4_pair_init lw=32
#    - 128 b128: A=default lw=64 vs B=+cond_b1,+ae_fast_decoder,+rfd4_pair_init lw=128
# 3. Finite CIF check + summary against Phase 2c base digests.
set -euo pipefail

CARD="${1:-0}"
OWNER="${2:-rfn-bh-nontrunk-gap-p3}"
BOOK_S="${3:-6000}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-nontrunk-gap-p3"
ROOT="$BASE_DIR/cand"
OUT="$BASE_DIR/out_p3_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
INP="/home/ttuser/rfn-census/inputs"
PART="p300c-dev"
CAND_LEVERS="+cond_b1,+ae_fast_decoder,+rfd4_pair_init"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

if [ -f "$HOME/.coworker/state/cardblock-qb2-${CARD}" ]; then
  echo "$(stamp) REFUSING blocked card: cardblock-qb2-${CARD}" >&2
  exit 75
fi

echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo ?) book_s=$BOOK_S ==="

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

# Wait for booking (refresh every 60s so --pull catches earliest free card).
while :; do
  python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$BOOK_S" --note "rfn-bh-nontrunk-gap p3 grade128 n=64 + 3-pair ABBA 512/256/128" >/dev/null 2>&1 || true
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

export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export TT_METAL_WATCHER_DISABLE=1
export TT_BIO_LEASE_TIMEOUT=1500

exec 9>"$HOME/spd_qb2_chip${CARD}.lock"
flock -w 600 9 || { echo "$(stamp) ERROR: could not acquire chip${CARD} flock" >&2; exit 2; }
trap 'rc=$?; echo "$rc" > "$OUT/run.exit"; python3 "$HOME/spd/feed/book.py" rm "$OWNER" 2>/dev/null || true; echo "$(stamp) === $OWNER exit rc=$rc ==="' EXIT

DEADLINE=$(( WIN_END - 90 ))
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === $OWNER ACTIVE on card=$CARD window=${WIN_START}..${WIN_END} deadline=$DEADLINE ==="

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0 --batches 1 --max-attempts 2 --heads-on-card)

run_fair() {
  local label="$1" need_s="$2" levers="$3" spec="$4" batch="$5" lw="$6" seed="$7"
  local dir="$OUT/$label"
  if [ -f "$OUT/$label.done" ]; then
    echo "$(stamp) [skip done] $label"
    return 0
  fi
  if ! room "$need_s"; then
    echo "$(stamp) [skip window] $label ($(( DEADLINE - $(date +%s) ))s left < ${need_s}s)"
    return 0
  fi
  rm -rf "$dir" && mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [fair] $label levers=${levers:-default} $spec b=$batch lw=$lw seed=$seed"
  if [ -z "$levers" ]; then
    timeout -s INT -k 60 660 env -u TT_BIO_LEVERS PYTHONPATH="$ROOT:$ROOT/perf" "$PY" \
      "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" --spec "$INP/$spec" --batch "$batch" --lane-width "$lw" --seed "$seed" --out "$dir" \
      > "$dir.log" 2>&1
  else
    timeout -s INT -k 60 660 env TT_BIO_LEVERS="$levers" PYTHONPATH="$ROOT:$ROOT/perf" "$PY" \
      "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" --spec "$INP/$spec" --batch "$batch" --lane-width "$lw" --seed "$seed" --out "$dir" \
      > "$dir.log" 2>&1
  fi
  touch "$OUT/$label.done"
  python3 - "$label" "$dir/runs.jsonl" <<'PY'
import json, pathlib, sys
label, p = sys.argv[1], pathlib.Path(sys.argv[2])
if not p.exists():
    print(f"[warn] {label} missing runs.jsonl", flush=True)
    sys.exit(0)
warm = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
warm = [r for r in warm if r.get("kind") == "warm" and r.get("phase") == "measure"]
if not warm:
    print(f"[warn] {label} no measure line", flush=True)
    sys.exit(0)
r = warm[-1]
ds = r.get("design_s")
b = r.get("batch")
sd = ds / b if (ds is not None and b) else None
sd_str = f"{sd:.4f}" if sd is not None else "None"
print(f"[ok] {label} design_s={ds} s/d={sd_str} aiclk={r.get('aiclk_mhz')} min={r.get('aiclk_min_mhz')} dig={r.get('digest','')[:12]}", flush=True)
PY
}

# 1. Official binder grade128: 128 b16 l16, n=64/arm, fail-fast on a-1000 collapse
run_fair "grade128/a-1000" 180 "" "pdl1-128.yaml" 16 16 1000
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
  run_fair "grade128/b-1000" 180 "$CAND_LEVERS" "pdl1-128.yaml" 16 16 1000
  for s in 1010 1100 1110; do
    run_fair "grade128/a-$s" 180 "" "pdl1-128.yaml" 16 16 "$s"
    run_fair "grade128/b-$s" 180 "$CAND_LEVERS" "pdl1-128.yaml" 16 16 "$s"
  done
else
  echo "$(stamp) FAIL_FAST_BASE_COLLAPSE: skipping remaining grade128 legs"
  touch "$OUT/FAIL_FAST_BASE_COLLAPSE"
fi

# 2. Clean 3-pair alternating ABBA (a1, b1, b2, a2, a3, b3)
for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba512_${leg}" 220 "" "pdl1-512.yaml" 4 4 1000
  else
    run_fair "abba512_${leg}" 220 "$CAND_LEVERS" "pdl1-512.yaml" 4 4 1000
  fi
done

for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba256_${leg}" 300 "" "pdl1-256.yaml" 32 16 1000
  else
    run_fair "abba256_${leg}" 300 "$CAND_LEVERS" "pdl1-256.yaml" 32 32 1000
  fi
done

for tag in "a1:base" "b1:cand" "b2:cand" "a2:base" "a3:base" "b3:cand"; do
  leg="${tag%%:*}"; side="${tag#*:}"
  if [ "$side" = "base" ]; then
    run_fair "abba128_${leg}" 340 "" "pdl1-128.yaml" 128 64 1000
  else
    run_fair "abba128_${leg}" 340 "$CAND_LEVERS" "pdl1-128.yaml" 128 128 1000
  fi
done

# 3. Grade128 CIF checks + flatten for quality.py grade
if [ -d "$OUT/grade128/b-1110" ] && [ -d "$OUT/grade128/a-1110" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" \
    --dirs "$OUT/grade128/b-1000" "$OUT/grade128/b-1010" "$OUT/grade128/b-1100" "$OUT/grade128/b-1110" \
    --out "$OUT/grade128_b_cifs.json" >/dev/null || true
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" \
    --dirs "$OUT/grade128/a-1000" "$OUT/grade128/a-1010" "$OUT/grade128/a-1100" "$OUT/grade128/a-1110" \
    --out "$OUT/grade128_a_cifs.json" >/dev/null || true
fi

# 4. Finite CIF check + ABBA summary
"$PY" - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json, math, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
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

ref_dig = {"512": "ef44736ffd59", "256": "daed23b9b29f", "128": "2e01a8c10943"}
bmap = {"512": 4, "256": 32, "128": 128}
for tag in ("512", "256", "128"):
    b = bmap[tag]
    a_r, b_r = [], []
    for leg in ("a1", "b1", "b2", "a2", "a3", "b3"):
        p = out / f"abba{tag}_{leg}" / "runs.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        w = [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]
        if not w:
            continue
        r = w[-1]
        (a_r if leg.startswith("a") else b_r).append(r)
        print(f"  {tag} {leg}: s/d={r['design_s']/b:.4f} aiclk={r.get('aiclk_mhz')}(min={r.get('aiclk_min_mhz')}) dig={r.get('digest','')[:12]}")
    if a_r and b_r:
        a = statistics.mean(r["design_s"] / b for r in a_r)
        c = statistics.mean(r["design_s"] / b for r in b_r)
        a1350 = statistics.mean((r["design_s"] / b) * r["aiclk_mhz"] / 1350.0 for r in a_r)
        c1350 = statistics.mean((r["design_s"] / b) * r["aiclk_mhz"] / 1350.0 for r in b_r)
        da = {r.get("digest", "")[:12] for r in a_r}
        db = {r.get("digest", "")[:12] for r in b_r}
        print(
            f"ABBA {tag} (nA={len(a_r)}, nB={len(b_r)}): "
            f"A={a:.4f} (@1350 {a1350:.4f}) -> B={c:.4f} (@1350 {c1350:.4f}) "
            f"raw={(c-a)/a*100:+.2f}% @1350={(c1350-a1350)/a1350*100:+.2f}% "
            f"digA={sorted(da)} (ref={ref_dig[tag]}) digB={sorted(db)}"
        )
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
