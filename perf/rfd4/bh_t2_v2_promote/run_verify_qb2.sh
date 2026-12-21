#!/usr/bin/env bash
# Detached BH default-promotion verification runner for rfn-bh-t2-v2-promote on qb2.
# 1. Runs card-free check_modes.py and targeted pytest inside tree (TT_VISIBLE_DEVICES="").
# 2. Books qb2 card (default 2, avoiding qb2:1 / rfn-bh-t1-sweep).
# 3. Runs multi-shape BH default smokes (TT_BIO_LEVERS unset):
#    - 128 b128 l64 (compare digest vs BH-T2-V2.md 24194c41345a)
#    - 256 b32 l16  (compare digest vs BH-T2-V2.md cc1f392c59bc)
#    - 352 b4 normal vs --fast (assert bit-identical digest)
#    - 512 b4 default ON (compare vs fd770ea84343) vs -t2_pk_in2,-t2_z8_fpu OFF (bc30114d4a32)
# 4. Runs finite-CIF check across all generated CIFs.
# 5. Re-runs grade128 n=64 (128 b64 l64) only if any of 128/256/512 digests shifted from BH-T2-V2.md.
set -euo pipefail

CARD="${1:-2}"
OWNER="${2:-rfn-bh-t2-v2-promote-v1}"
BOOK_S="${3:-2400}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2-v2-promote"
ROOT="$BASE_DIR/tree"
OUT="$BASE_DIR/out_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
INP="/home/ttuser/rfn-census/inputs"
PART="p300c-dev"
OFF_512="-t2_pk_in2,-t2_z8_fpu"
EXP_128="24194c41345a"
EXP_256="cc1f392c59bc"
EXP_512_ON="fd770ea84343"
EXP_512_OFF="bc30114d4a32"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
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

echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) book_s=$BOOK_S ==="

# 0. Card-free checks before booking wait
echo "$(stamp) [cpu] check_modes.py"
TT_VISIBLE_DEVICES="" "$PY" "$ROOT/perf/rfd4/wh_pair_ws/check_modes.py" 2>&1 | tee "$OUT/check_modes.txt"
echo "$(stamp) [cpu] pytest"
TT_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  -k 'not test_compute_and_reader_kernel_invariants' \
  "$ROOT/tests/test_rfd4_bh_t2.py" \
  "$ROOT/tests/test_rfd4_trunk_fidelity.py" \
  "$ROOT/tests/test_rfd4_bh_tok_w8.py" \
  "$ROOT/tests/test_rfd4_bh_t1_or.py" \
  "$ROOT/tests/test_rfd4_wh_t2.py" \
  "$ROOT/tests/test_tuning_flag_docs.py" \
  2>&1 | tee "$OUT/pytest_cpu.txt"

export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"

while :; do
  read -r WIN_START WIN_END WIN_CARD <<< "$(read_window)"
  if [ "$WIN_START" = "0" ]; then
    python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$BOOK_S" --note "rfn-bh-t2-v2-promote multi-shape smokes + optional grade128" >/dev/null 2>&1 || true
    read -r WIN_START WIN_END WIN_CARD <<< "$(read_window)"
  fi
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
  echo "$(stamp) [fair] $label (levers=${levers:-<default>})"
  if [ -z "$levers" ]; then
    timeout -s INT -k 60 900 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" "$@" --out "$dir"
  else
    timeout -s INT -k 60 900 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
      "${FAIR_BASE[@]}" "$@" --out "$dir"
  fi
  touch "$OUT/$label.done"
}

# 1. 128 b128 l64 default ON (expect 24194c41345a)
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair s128_default 260 "" "${C128[@]}"

# 2. 256 b32 l16 default ON (expect cc1f392c59bc)
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair s256_default 240 "" "${C256[@]}"

# 3. 352 b4 normal vs --fast (assert bit-identical digest)
C352=(--spec "$INP/pdl1-352.yaml" --batch 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
if [ ! -f "$INP/pdl1-352.yaml" ]; then
  C352=(--spec "$INP/pdl1-352.yml" --batch 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
fi
run_fair s352_normal 180 "" "${C352[@]}"
run_fair s352_fast 180 "" "${C352[@]}" --fast

# 4. 512 b4 default ON (expect fd770ea84343) vs -t2_pk_in2,-t2_z8_fpu OFF (expect bc30114d4a32)
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair s512_default 220 "" "${C512[@]}"
run_fair s512_off 220 "$OFF_512" "${C512[@]}"

# Check whether any digest shifted from BH-T2-V2.md
SHIFTED="$("$PY" - "$OUT" "$EXP_128" "$EXP_256" "$EXP_512_ON" "$EXP_512_OFF" <<'PY'
import json, sys
from pathlib import Path
out, e128, e256, e512_on, e512_off = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
checks = [
    ("s128_default", e128),
    ("s256_default", e256),
    ("s512_default", e512_on),
    ("s512_off", e512_off),
]
diffs = []
for label, exp in checks:
    p = out / label / "runs.jsonl"
    if not p.exists():
        diffs.append(f"{label}:missing"); continue
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    w = [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]
    if not w:
        diffs.append(f"{label}:empty"); continue
    d = str(w[0].get("digest", ""))[:12]
    if d != exp:
        diffs.append(f"{label}:{d}!={exp}")
print("same" if not diffs else "shifted:" + ",".join(diffs))
PY
)"
echo "$(stamp) [digests] $SHIFTED"

# 5. Re-run grade128 n=64 only if any digest shifted
if [[ "$SHIFTED" == shifted:* ]]; then
  G128=(--spec "$INP/pdl1-128.yaml" --batch 64 --lane-width 64 --batches 1 --max-attempts 2 --heads-on-card)
  run_fair "grade128/a-1000" 180 "-t2_pk_all,-t2_pk_in2,-t2_z8_fpu" "${G128[@]}" --seed 1000
  run_fair "grade128/b-1000" 180 "" "${G128[@]}" --seed 1000
fi

# 6. Finite CIF check across all generated CIF dirs
CIF_DIRS=()
for d in s128_default s256_default s352_normal s352_fast s512_default s512_off grade128/a-1000 grade128/b-1000; do
  [ -d "$OUT/$d" ] && CIF_DIRS+=("$OUT/$d")
done
if [ "${#CIF_DIRS[@]}" -gt 0 ]; then
  echo "$(stamp) [cifs] checking ${#CIF_DIRS[@]} dirs"
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "${CIF_DIRS[@]}" --out "$OUT/cifs_all.json" 2>&1 | tee "$OUT/cifs_all.txt" || true
fi

# 7. Summary JSON + stdout
"$PY" - "$OUT" "$EXP_128" "$EXP_256" "$EXP_512_ON" "$EXP_512_OFF" <<'PY'
import json, sys
from pathlib import Path
out, e128, e256, e512_on, e512_off = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
summary = {
    "expected_digests": {
        "s128_default": e128,
        "s256_default": e256,
        "s512_default": e512_on,
        "s512_off": e512_off,
    },
    "legs": {},
}
for label in ("s128_default", "s256_default", "s352_normal", "s352_fast", "s512_default", "s512_off", "grade128/a-1000", "grade128/b-1000"):
    p = out / label / "runs.jsonl"
    if not p.exists():
        continue
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    w = [r for r in rows if r.get("kind") == "warm" and r.get("phase") == "measure"]
    if w:
        r = w[0]
        clk = r.get("aiclk_mhz")
        ds = r.get("design_s")
        info = {
            "design_s": ds,
            "aiclk_mhz": clk,
            "aiclk_min_mhz": r.get("aiclk_min_mhz"),
            "design_s_at1350": (ds * clk / 1350.0) if (ds and clk) else None,
            "foreign_cores_median": r.get("foreign_cores_median"),
            "write_s": r.get("write_s"),
            "digest": str(r.get("digest", ""))[:12],
            "full_digest": r.get("digest"),
        }
        summary["legs"][label] = info
        print(f"  {label}: ds={ds:.3f} aiclk={clk}(min={r.get('aiclk_min_mhz')}) @1350={info['design_s_at1350']:.3f} fcores={info['foreign_cores_median']} digest={info['digest']}")
if "s352_normal" in summary["legs"] and "s352_fast" in summary["legs"]:
    n, f = summary["legs"]["s352_normal"]["full_digest"], summary["legs"]["s352_fast"]["full_digest"]
    summary["s352_normal_vs_fast_equal"] = (n == f)
    print(f"  352 normal==fast: {n == f}")
if "s512_default" in summary["legs"] and "s512_off" in summary["legs"]:
    a, b = summary["legs"]["s512_off"]["design_s_at1350"], summary["legs"]["s512_default"]["design_s_at1350"]
    print(f"  512 default vs off @1350: {a:.3f} -> {b:.3f} ({(a-b)/a*100:+.2f}%)")
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
