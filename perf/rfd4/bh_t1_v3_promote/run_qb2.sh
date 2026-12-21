#!/usr/bin/env bash
# Detached promotion verification runner for rfn-bh-t1-v3-promote on qb2.
# Tests default BH_NORMAL_LEVERS / BH_FAST_LEVERS (70 levers, TT_BIO_LEVERS unset)
# against TT_BIO_LEVERS=-trimul_t1_v3 (69 levers).
# Runs:
#   1. Card-free check_modes.py + targeted pytest
#   2. 3-pair alternating D-rfn-252 ABBA on 512 b4 (on1, off1, off2, on2, on3, off3)
#   3. Multi-shape smokes with TT_BIO_LEVERS unset: 128 b128, 256 b32, 352 b4 normal & --fast
#   4. Finite-CIF check across all generated CIFs (excluding inputs/*.cif)
set -euo pipefail

CARD="${1:-0}"
OWNER="${2:-rfn-bh-t1-v3-promote}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t1-v3-promote"
ROOT="$BASE_DIR/tree"
OUT="$BASE_DIR/out_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
INP="/home/ttuser/rfn-census/inputs"
PART="p300c-dev"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export PYTHONPATH="$ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

if [ -f "$HOME/.coworker/state/cardblock-qb2-${CARD}" ]; then
  echo "$(stamp) REFUSING blocked card: cardblock-qb2-${CARD}" >&2
  exit 75
fi

echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="

# 1. Card-free verification (devices masked)
echo "$(stamp) [card-free] check_modes.py"
TT_VISIBLE_DEVICES="" "$PY" "$ROOT/perf/rfd4/wh_pair_ws/check_modes.py" > "$OUT/check_modes.json"
cat "$OUT/check_modes.json"

echo "$(stamp) [card-free] pytest"
(cd "$ROOT" && TT_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_rfd4_trunk_fidelity.py \
  tests/test_rfd4_bh_t1_or.py \
  tests/test_rfd4_bh_t2.py \
  tests/test_trimul_in_t1.py \
  tests/test_rfd4_wh_t1_lut2z_ns.py \
  tests/test_rfd4_wh_t2.py \
  tests/test_tuning_flag_docs.py) > "$OUT/pytest.log" 2>&1 || {
    echo "$(stamp) CARD-FREE PYTEST FAILED" >&2
    cat "$OUT/pytest.log" >&2
    exit 1
  }
tail -n 5 "$OUT/pytest.log"

# 2. Acquire card lock for device runs
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export TT_METAL_WATCHER_DISABLE=1
export TT_BIO_LEASE_TIMEOUT=1500

exec 9>"$HOME/spd_qb2_chip${CARD}.lock"
flock -w 300 9 || { echo "$(stamp) ERROR: could not acquire chip${CARD} flock" >&2; exit 2; }
trap 'rc=$?; echo "$rc" > "$OUT/run.exit"; python3 "$HOME/spd/feed/book.py" rm "$OWNER" 2>/dev/null || true; echo "$(stamp) === $OWNER exit rc=$rc ==="' EXIT

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" mode="$2"; shift 2
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  local dir="$OUT/$label"
  rm -rf "$dir" && mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [fair] $label (mode=$mode)"
  if [ "$mode" = "ON" ]; then
    timeout -s INT -k 60 600 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" "$@" --out "$dir"
  elif [ "$mode" = "OFF" ]; then
    timeout -s INT -k 60 600 env TT_BIO_LEVERS="-trimul_t1_v3" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" "$@" --out "$dir"
  elif [ "$mode" = "FAST" ]; then
    timeout -s INT -k 60 600 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" --fast "$@" --out "$dir"
  else
    echo "$(stamp) ERROR: unknown mode $mode" >&2; exit 3
  fi
  touch "$OUT/$label.done"
}

# 3. 3-pair alternating D-rfn-252 ABBA on 512 b4: ON (TT_BIO_LEVERS unset) vs OFF (-trimul_t1_v3)
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_off1 OFF "${C512[@]}"
run_fair abba512_on1  ON  "${C512[@]}"
run_fair abba512_on2  ON  "${C512[@]}"
run_fair abba512_off2 OFF "${C512[@]}"
run_fair abba512_off3 OFF "${C512[@]}"
run_fair abba512_on3  ON  "${C512[@]}"

# 4. Multi-shape BH smokes with TT_BIO_LEVERS unset
run_fair smoke128_on     ON   --spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_fair smoke256_on     ON   --spec "$INP/pdl1-256.yaml" --batch 32  --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_fair smoke352_normal ON   --spec "$INP/pdl1-352.yaml" --batch 4   --lane-width 4  --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
run_fair smoke352_fast   FAST --spec "$INP/pdl1-352.yaml" --batch 4   --lane-width 4  --batches 1 --max-attempts 2 --seed 1000 --heads-on-card

# 5. Finite-CIF check across all generated CIFs (exclude inputs/*.cif)
echo "$(stamp) [cifs] checking all generated CIFs"
"$PY" - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path

out = Path(sys.argv[1])
cifs = sorted(p for p in out.rglob("*.cif") if "inputs" not in p.parts)
n_total = 0
n_empty = 0
n_nonfinite = 0
bad_files = []
for p in cifs:
    n_total += 1
    atoms = 0
    bad = False
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith(("ATOM ", "HETATM ")):
            parts = line.split()
            atoms += 1
            for tok in parts:
                pass
            # Parse x, y, z columns from standard mmCIF ATOM/HETATM lines
            # Check via float scan on coordinate-like fields (cols 10..12 in mmCIF or PDB fixed)
            try:
                if len(parts) >= 13:
                    xyz = (float(parts[10]), float(parts[11]), float(parts[12]))
                else:
                    continue
                if not all(math.isfinite(v) for v in xyz):
                    bad = True
            except ValueError:
                pass
    if atoms == 0:
        n_empty += 1
        bad_files.append((str(p), "empty"))
    elif bad:
        n_nonfinite += 1
        bad_files.append((str(p), "nonfinite"))

res = {"n_cifs": n_total, "n_empty": n_empty, "n_nonfinite": n_nonfinite, "bad_files": bad_files[:20], "ok": (n_total > 0 and n_empty == 0 and n_nonfinite == 0)}
(out / "cifs_all.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
if not res["ok"]:
    raise SystemExit(1)
PY

# 6. Summary JSON
"$PY" - "$OUT" <<'PY'
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])

def load_warm(label):
    p = out / label / "runs.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]

def load_digests(label):
    p = out / label / "runs.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    ds = []
    for r in rows:
        if r.get("digest"):
            ds.append(r["digest"])
    return ds

summary = {"abba512": {}, "smokes": {}}

off_rows, on_rows = [], []
for leg in ("off1", "off2", "off3"):
    rs = load_warm(f"abba512_{leg}")
    off_rows.extend(rs)
    for i, r in enumerate(rs):
        print(f"  512 {leg}[{i}]: ds={r['design_s']:.3f} aiclk={r.get('aiclk_mhz')}(min={r.get('aiclk_min_mhz')}) fcores={r.get('foreign_cores_median')} digest={r.get('digest')}")
for leg in ("on1", "on2", "on3"):
    rs = load_warm(f"abba512_{leg}")
    on_rows.extend(rs)
    for i, r in enumerate(rs):
        print(f"  512 {leg}[{i}]: ds={r['design_s']:.3f} aiclk={r.get('aiclk_mhz')}(min={r.get('aiclk_min_mhz')}) fcores={r.get('foreign_cores_median')} digest={r.get('digest')}")

if off_rows and on_rows:
    a = statistics.mean(r["design_s"] for r in off_rows)
    b = statistics.mean(r["design_s"] for r in on_rows)
    ca = statistics.median(r["aiclk_mhz"] for r in off_rows if r.get("aiclk_mhz"))
    cb = statistics.median(r["aiclk_mhz"] for r in on_rows if r.get("aiclk_mhz"))
    a1350 = statistics.mean(r["design_s"] * r["aiclk_mhz"] / 1350.0 for r in off_rows)
    b1350 = statistics.mean(r["design_s"] * r["aiclk_mhz"] / 1350.0 for r in on_rows)
    d_raw = a - b
    d_1350 = a1350 - b1350
    off_digs = sorted({r.get("digest") for r in off_rows if r.get("digest")})
    on_digs = sorted({r.get("digest") for r in on_rows if r.get("digest")})
    summary["abba512"] = {
        "n_off": len(off_rows), "n_on": len(on_rows),
        "off_mean_s": a, "on_mean_s": b,
        "off_aiclk_med": ca, "on_aiclk_med": cb,
        "off_1350_s": a1350, "on_1350_s": b1350,
        "gain_raw_pct": d_raw / a * 100.0,
        "gain_1350_pct": d_1350 / a1350 * 100.0,
        "off_digests": off_digs, "on_digests": on_digs,
    }
    print(f"ABBA 512 b4 (nOff={len(off_rows)}, nOn={len(on_rows)}): OFF={a:.3f}s (@{ca:.0f}->{a1350:.3f}) ON={b:.3f}s (@{cb:.0f}->{b1350:.3f}) raw={d_raw:+.3f}s ({d_raw/a*100:+.2f}%) @1350={d_1350:+.3f}s ({d_1350/a1350*100:+.2f}%)")
    print(f"  digests OFF={off_digs} ON={on_digs}")

for lbl in ("smoke128_on", "smoke256_on", "smoke352_normal", "smoke352_fast"):
    rs = load_warm(lbl)
    digs = sorted({r.get("digest") for r in rs if r.get("digest")})
    summary["smokes"][lbl] = {
        "n": len(rs),
        "mean_s": statistics.mean(r["design_s"] for r in rs) if rs else None,
        "aiclk_med": statistics.median(r["aiclk_mhz"] for r in rs if r.get("aiclk_mhz")) if rs else None,
        "digests": digs,
    }
    print(f"SMOKE {lbl}: {summary['smokes'][lbl]}")

(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
