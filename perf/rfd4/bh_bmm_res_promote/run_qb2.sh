#!/usr/bin/env bash
# rfn-bh-bmm-res-promote multi-shape smoke + finite-CIF verification on qb2 (Blackhole p300c).
#   0. perf/rfd4/wh_pair_ws/check_modes.py (BH=57/57, WH=61/61, trimul_bres_bh_dram in BH_* + TRAIN_DROPS)
#   1. smoke_352_normal vs smoke_352_fast (bit-identical digest, AICLK >= 1200 MHz)
#   2. smoke_128_b128 (default BH_NORMAL_LEVERS, env unset, AICLK >= 1200 MHz)
#   3. smoke_256_b32 (default BH_NORMAL_LEVERS, env unset, AICLK >= 1200 MHz)
#   4. smoke_512_b4 (default BH_NORMAL_LEVERS, env unset, AICLK >= 1200 MHz, digest == dd62fed92c0e)
#   5. Finite-CIF check across all generated CIFs (excluding inputs/*.cif)
#
# Usage: run_qb2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-2}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-bmm-res-promote/out_c${CARD}}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-bmm-res-promote"
ROOT="${ROOT:-$BASE_DIR/tree}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"
OWNER="rfn-bh-bmm-res-promote"
BOOK="${BOOK:-/home/ttuser/spd/feed/book.py}"
WINDOW_S="${WINDOW_S:-1800}"
WAIT_FOR_BOOK="${WAIT_FOR_BOOK:-1}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-900}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

cleanup() {
  if [ -f "$BOOK" ]; then
    python3 "$BOOK" rm "$OWNER" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ "$WAIT_FOR_BOOK" = "1" ] && [ -f "$BOOK" ]; then
  read -r BSTART BEND < <(python3 "$BOOK" add "$OWNER" "$CARD" "$WINDOW_S" --note "rfn-bh-bmm-res-promote smokes 352/128/256/512 + CIF")
  echo "$(stamp) booked card=$CARD window=${BSTART}..${BEND} (${WINDOW_S}s)"
  while true; do
    ACTIVE="$(python3 "$BOOK" active "$CARD" --except "$OWNER" 2>&1 || true)"
    NOW="$(date +%s)"
    if [ "$NOW" -ge "$BSTART" ] && [ -z "$ACTIVE" ]; then
      echo "$(stamp) card $CARD active ($OWNER) and free"
      break
    fi
    # Pull forward if earlier job ended early
    read -r NSTART NEND < <(python3 "$BOOK" add "$OWNER" "$CARD" "$WINDOW_S" --note "rfn-bh-bmm-res-promote smokes 352/128/256/512 + CIF")
    BSTART="$NSTART"
    BEND="$NEND"
    echo "$(stamp) waiting card=$CARD active=${ACTIVE:-none} start=$BSTART now=$NOW"
    sleep 30
  done
fi

echo "$(stamp) === bh-bmm-res-promote start host=$(hostname) card=$CARD part=$PART root=$ROOT sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="

"$PY" "$ROOT/perf/rfd4/wh_pair_ws/check_modes.py"

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" fast_flag="$2"; shift 2
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  local dir="$OUT/$label"
  rm -rf "$dir"
  mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [fair] $label fast=$fast_flag levers=<default>"
  local -a cmd=("$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py")
  if [ "$fast_flag" = "1" ]; then cmd+=(--fast); fi
  cmd+=("${FAIR_BASE[@]}" "$@" --out "$dir")
  local rc=0
  timeout -s INT -k 60 900 env -u TT_BIO_LEVERS "${cmd[@]}" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

C352=(--spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair smoke_352_normal 0 "${C352[@]}"
run_fair smoke_352_fast   1 "${C352[@]}"

C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair smoke_128_b128 0 "${C128[@]}"

C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair smoke_256_b32 0 "${C256[@]}"

C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair smoke_512_b4 0 "${C512[@]}"

echo "$(stamp) === verify digests, clocks, and CIF finiteness ==="
"$PY" - "$OUT" <<'PY'
import json, math, pathlib, re, sys

out = pathlib.Path(sys.argv[1])
def warm_row(label):
    p = out / label / "runs.jsonl"
    for ln in p.read_text().splitlines():
        r = json.loads(ln)
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            return r
    raise RuntimeError(f"no warm measure row in {p}")

rows = {}
for label in ("smoke_352_normal", "smoke_352_fast", "smoke_128_b128", "smoke_256_b32", "smoke_512_b4"):
    r = warm_row(label)
    rows[label] = r
    print(f"SMOKE {label}: design_s={r.get('design_s')} wall_s={r.get('wall_s')} aiclk={r.get('aiclk_mhz')} "
          f"aiclk_min={r.get('aiclk_min_mhz')} digest={str(r.get('digest',''))[:12]}")

dn = rows["smoke_352_normal"].get("digest")
df = rows["smoke_352_fast"].get("digest")
print(f"FAST_CHECK: normal={str(dn)[:12]} fast={str(df)[:12]} match={dn == df and dn is not None}")
if dn != df or dn is None:
    raise SystemExit("FAIL: 352 b4 normal vs --fast digest mismatch")

d512 = str(rows["smoke_512_b4"].get("digest", ""))
want512 = "dd62fed92c0e"
print(f"DIGEST_512: got={d512[:12]} want={want512} match={d512.startswith(want512)}")
if not d512.startswith(want512):
    raise SystemExit(f"FAIL: 512 b4 digest mismatch: got {d512} want prefix {want512}")

# Check clocks >= 1200 MHz
bad_clocks = [k for k, r in rows.items() if (r.get("aiclk_mhz") or 0) < 1200]
if bad_clocks:
    print(f"WARN_CLOCKS_BELOW_1200: {bad_clocks}")

# Check generated CIFs (exclude inputs/*.cif template masked atoms)
cifs = sorted(p for p in out.rglob("*.cif") if "inputs" not in p.parts)
total_atoms = 0
nonfinite = 0
empty_cifs = 0
for p in cifs:
    cols = []
    idx = None
    atoms = 0
    for ln in p.read_text(errors="replace").splitlines():
        if ln.startswith("_atom_site."):
            cols.append(ln.split()[0])
            continue
        if ln.startswith(("ATOM ", "HETATM")):
            if idx is None:
                idx = [cols.index(k) for k in ("_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z")]
            atoms += 1
            parts = ln.split()
            for i in idx:
                tok = parts[i]
                if tok in ("?", ".") or tok.lower() in ("nan", "inf", "-inf", "+inf"):
                    nonfinite += 1
                else:
                    try:
                        v = float(tok)
                        if not math.isfinite(v):
                            nonfinite += 1
                    except ValueError:
                        nonfinite += 1
    total_atoms += atoms
    if atoms == 0:
        empty_cifs += 1
print(f"CIFS: total={len(cifs)} atoms={total_atoms} empty={empty_cifs} nonfinite={nonfinite}")
if len(cifs) == 0 or empty_cifs > 0 or nonfinite > 0:
    raise SystemExit(f"FAIL: CIF check failed total={len(cifs)} empty={empty_cifs} nonfinite={nonfinite}")

(out / "summary.json").write_text(json.dumps({
    "ok": True,
    "bad_clocks": bad_clocks,
    "rows": {k: {
        "design_s": r.get("design_s"),
        "wall_s": r.get("wall_s"),
        "aiclk_mhz": r.get("aiclk_mhz"),
        "aiclk_min_mhz": r.get("aiclk_min_mhz"),
        "digest": r.get("digest"),
        "power_w": r.get("power_w"),
        "featurize_s": r.get("featurize_s"),
        "write_s": r.get("write_s"),
    } for k, r in rows.items()},
    "cifs": {"total": len(cifs), "atoms": total_atoms, "empty": empty_cifs, "nonfinite": nonfinite},
}, indent=2, sort_keys=True) + "\n")
print("ALL_OK")
PY
echo "$(stamp) === bh-bmm-res-promote done ==="
