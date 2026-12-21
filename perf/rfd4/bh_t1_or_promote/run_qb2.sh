#!/usr/bin/env bash
# Detached waiter + promotion smoke runner for rfn-bh-t1-or-promote on qb2.
# Runs default BH_NORMAL_LEVERS / BH_FAST_LEVERS (TT_BIO_LEVERS unset) with trimul_t1_or promoted:
#   - 352 b4 normal vs --fast (bit-identical digest)
#   - 512 b4 vs BH-T1-OR.md a47719172eec
#   - 256 b32 l16 vs BH-T1-OR.md 84e448eadff1
#   - 128 b128 l64 vs BH-T1-OR.md 0e89559eab26
#   - Finite-CIF scan across all generated CIFs (excluding inputs/*.cif)
set -euo pipefail

CARD="${1:-1}"
OWNER="${2:-rfn-bh-t1-or-promote}"
BOOK_S="${3:-2400}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t1-or-promote"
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
  python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$BOOK_S" --note "rfn-bh-t1-or-promote smokes 352/512/256/128 + CIF" >/dev/null 2>&1 || true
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

"$PY" "$ROOT/perf/rfd4/wh_pair_ws/check_modes.py" | tee "$OUT/check_modes.json"

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_smoke() {
  local label="$1" need_s="$2"; shift 2
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    echo "$(stamp) [skip window] $label ($(( DEADLINE - $(date +%s) ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  rm -rf "$dir" && mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [smoke] $label"
  timeout -s INT -k 60 900 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
    "${FAIR_BASE[@]}" "$@" --out "$dir"
  touch "$OUT/$label.done"
}

run_smoke smoke_352_b4_normal 200 --spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_smoke smoke_352_b4_fast   200 --fast --spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_smoke smoke_512_b4        240 --spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_smoke smoke_256_b32       300 --spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_smoke smoke_128_b128      320 --spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card

"$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" \
  --dirs "$OUT/smoke_352_b4_normal" "$OUT/smoke_352_b4_fast" "$OUT/smoke_512_b4" "$OUT/smoke_256_b32" "$OUT/smoke_128_b128" \
  --out "$OUT/smoke_cifs.json" || true

"$PY" - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path

out = Path(sys.argv[1])
expected = {
    "smoke_512_b4": "a47719172eec",
    "smoke_256_b32": "84e448eadff1",
    "smoke_128_b128": "0e89559eab26",
}
summary = {"legs": {}, "checks": {}}
ok = True

for label in ("smoke_352_b4_normal", "smoke_352_b4_fast", "smoke_512_b4", "smoke_256_b32", "smoke_128_b128"):
    p = out / label / "runs.jsonl"
    if not p.exists():
        summary["legs"][label] = {"missing": True}
        ok = False
        continue
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    warm = [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]
    if not warm:
        summary["legs"][label] = {"missing_warm": True}
        ok = False
        continue
    r = warm[0]
    aiclk = r.get("aiclk_mhz")
    entry = {
        "design_s": r.get("design_s"),
        "wall_s": r.get("wall_s"),
        "aiclk_mhz": aiclk,
        "aiclk_min_mhz": r.get("aiclk_min_mhz"),
        "foreign_cores_median": r.get("foreign_cores_median"),
        "digest": r.get("digest"),
        "design_s_1350": (r["design_s"] * aiclk / 1350.0) if aiclk else None,
    }
    summary["legs"][label] = entry
    print(f"  {label}: ds={entry['design_s']:.3f}s (@{aiclk}->{entry['design_s_1350']:.3f}s @1350) min={entry['aiclk_min_mhz']} digest={entry['digest']}")
    if not aiclk or aiclk < 1200:
        summary["checks"][f"{label}_aiclk"] = False
        ok = False
    else:
        summary["checks"][f"{label}_aiclk"] = True
    if label in expected:
        match = bool(entry["digest"] and entry["digest"].startswith(expected[label]))
        summary["checks"][f"{label}_digest"] = match
        if not match:
            print(f"  FAIL digest {label}: got {entry['digest']} expected {expected[label]}")
            ok = False

dn = summary["legs"].get("smoke_352_b4_normal", {}).get("digest")
df = summary["legs"].get("smoke_352_b4_fast", {}).get("digest")
match352 = bool(dn and df and dn == df)
summary["checks"]["smoke_352_normal_eq_fast"] = match352
if not match352:
    print(f"  FAIL 352 normal vs fast digest: {dn} vs {df}")
    ok = False

# Finite-CIF scan across all generated CIFs (exclude inputs/*.cif)
total_cifs = 0
total_atoms = 0
nonfinite = 0
bad_files = []
for cif in sorted(out.rglob("*.cif")):
    if "inputs" in cif.parts:
        continue
    total_cifs += 1
    file_bad = 0
    for ln in cif.read_text(errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            parts = ln.split()
            if len(parts) >= 13:
                try:
                    x, y, z = float(parts[10]), float(parts[11]), float(parts[12])
                    total_atoms += 1
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        nonfinite += 1
                        file_bad += 1
                except ValueError:
                    nonfinite += 1
                    file_bad += 1
    if file_bad:
        bad_files.append((str(cif), file_bad))
summary["cifs"] = {"total": total_cifs, "atoms": total_atoms, "nonfinite": nonfinite, "bad_files": bad_files[:20]}
print(f"CIFS: total={total_cifs} atoms={total_atoms} nonfinite={nonfinite}")
if nonfinite or total_cifs == 0:
    ok = False

summary["ok"] = ok
(out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(f"SUMMARY_OK={ok}")
sys.exit(0 if ok else 1)
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
