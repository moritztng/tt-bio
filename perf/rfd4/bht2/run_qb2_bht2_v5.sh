#!/usr/bin/env bash
# rfn-bh-t2 Phase 2E runner on qb2 (Blackhole p300c-dev):
# 1. Verify restoring T2 CB order (c_8/c_9/c_13/c_16 matching 3e27f0747f) cures grade128_base_* collapse.
# 2. Run fixed t2pk_probe_pk2.py (pk_in=1 vs pk_in=2 under ln_batch=True, no_gb, rt_alias, drop_var).
# 3. Complete official grade128 (4 seeds x 16 = n=64/arm, --heads-on-card).
# 4. Run 256 b32 2-pair ABBA + smoke_352_cand if booking time remains.
# Dynamically tracks windows.tsv + pulls forward via book.py add; releases booking on exit.
# Never touches qb2:3 (clock-guard).
set -euo pipefail

CARD="${1:-2}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2"
ROOT="${ROOT:-$BASE_DIR/tree_v5}"
OUT="${OUT:-$BASE_DIR/out_v5_c${CARD}}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"
OWNER="rfn-bh-t2"
BOOK_PY="/home/ttuser/spd/feed/book.py"
WIN_SEC="${WIN_SEC:-2100}"
WIN_NOTE="${WIN_NOTE:-rfn-bh-t2 v5 cb-order base128 check + grade128 n=64 + pk2 probe + 256 ABBA}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-t2-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1200}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
win_bounds() {
  awk -v o="$OWNER" '$3==o {print $1, $2; exit}' /home/ttuser/spd/feed/windows.tsv 2>/dev/null || true
}

echo "$(stamp) === rfn-bh-t2 v5 waiter start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="

while true; do
  read -r START END < <(win_bounds || echo "0 0")
  if [ "${END:-0}" -eq 0 ]; then
    echo "$(stamp) ERROR: no booking for $OWNER in windows.tsv" >&2
    exit 1
  fi
  NOW="$(date +%s)"
  if [ "$NOW" -lt "$START" ]; then
    python3 "$BOOK_PY" add "$OWNER" "$CARD" "$WIN_SEC" --note "$WIN_NOTE" >/dev/null 2>&1 || true
    read -r START END < <(win_bounds || echo "$START $END")
  fi
  if [ "$NOW" -ge "$(( END - 120 ))" ]; then
    echo "$(stamp) ERROR: booking already nearly ended (now=$NOW end=$END)" >&2
    exit 1
  fi
  if [ "$NOW" -ge "$START" ]; then
    holder="$(python3 "$BOOK_PY" active "$CARD" --except "$OWNER" 2>/dev/null || echo "")"
    if [ -z "$holder" ]; then
      LOCK="/home/ttuser/spd_qb2_chip${CARD}.lock"
      exec 9>"$LOCK"
      if flock -n 9; then
        echo "$(stamp) acquired booking + flock card=$CARD window=${START}..${END}"
        break
      fi
      exec 9>&-
    else
      echo "$(stamp) waiting: card=$CARD active=$holder"
    fi
  else
    wait_s=$(( START - NOW ))
    echo "$(stamp) waiting ${wait_s}s for booking start ($START..$END)"
  fi
  sleep 30
done

cleanup() {
  local rc=$?
  echo "$(stamp) === rfn-bh-t2 v5 exit rc=$rc; releasing booking $OWNER ==="
  python3 "$BOOK_PY" rm "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

room() {
  read -r _ END_CUR < <(win_bounds || echo "0 $END")
  [ $(( END_CUR - $(date +%s) - 90 )) -ge "$1" ]
}

check_cif() {
  local cif="$1"
  "$PY" - "$cif" <<'PY'
import math, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("MISSING", p); raise SystemExit(2)
lines = p.read_text().splitlines()
hdr = [l.strip() for l in lines if l.startswith("_atom_site.")]
ix = {h: i for i, h in enumerate(hdr)}
cas = [l.split() for l in lines if l.startswith("ATOM ") and l.split()[ix["_atom_site.label_atom_id"]]=="CA"]
pts = [(float(a[ix["_atom_site.Cartn_x"]]), float(a[ix["_atom_site.Cartn_y"]]), float(a[ix["_atom_site.Cartn_z"]])) for a in cas]
mx = sum(c[0] for c in pts)/len(pts); my = sum(c[1] for c in pts)/len(pts); mz = sum(c[2] for c in pts)/len(pts)
rg = math.sqrt(sum((c[0]-mx)**2+(c[1]-my)**2+(c[2]-mz)**2 for c in pts)/len(pts))
ds = [math.sqrt(sum((pts[i][k]-pts[i+1][k])**2 for k in range(3))) for i in range(len(pts)-1)]
bad = sum(1 for d in ds if not (3.0<=d<=4.6))/len(ds)
print(f"CIF {p.name}: rg={rg:.3f} bad={bad:.4f}")
if bad > 0.05:
    raise SystemExit(1)
PY
}

CAND_EXTRA="t2_ln_nogb,t2_pk_mb4,t2_rt_alias,t2_pk_in1"
CAND_FULL="$("$PY" -c "
from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS
extra = [x for x in '$CAND_EXTRA'.split(',') if x]
print(','.join(sorted(BH_NORMAL_LEVERS | set(extra))))
")"
echo "$(stamp) CAND_FULL count=$(echo "$CAND_FULL" | tr ',' '\n' | wc -l)"

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)
run_fair() {
  local label="$1" need_s="$2" levers="$3"; shift 3
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    read -r _ END_CUR < <(win_bounds || echo "0 $END")
    echo "$(stamp) [skip window] $label ($(( END_CUR - $(date +%s) - 90 ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  rm -rf "$dir"
  echo "$(stamp) [fair] $label levers=${levers:+<cand>}${levers:-<default>}"
  local rc=0
  if [ -n "$levers" ]; then
    timeout -s INT -k 60 600 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" "${FAIR_BASE[@]}" "$@" --out "$dir" || rc=$?
  else
    timeout -s INT -k 60 600 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" "${FAIR_BASE[@]}" "$@" --out "$dir" || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

# Stage 1: verify grade128_base_1000 IMMEDIATELY (aborts full grade128 if base is still broken!)
CG128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
run_fair "grade128_base_1000" 150 "" "${CG128[@]}" --seed 1000
BASE_OK=0
if check_cif "$OUT/grade128_base_1000/b16/measure-s1010/pdl1_binder_128_s1010_d0.cif"; then
  echo "$(stamp) [stage1] BASE128 HEALTHY! CB-order fix verified."
  BASE_OK=1
else
  echo "$(stamp) [stage1] BASE128 STILL BROKEN even with restored CB order!"
fi

# Stage 2: quick pk_in=1 vs pk_in=2 probe on 512x4 (now fixed TILE_LAYOUT)
if [ ! -f "$OUT/probe_pk2.done" ] && room 180; then
  rm -f "$OUT/probe_pk2.jsonl"
  echo "$(stamp) [stage2] t2pk_probe_pk2.py"
  timeout -s INT -k 30 300 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bht2/t2pk_probe_pk2.py" \
    --reps 12 --rounds 4 --out "$OUT/probe_pk2.jsonl" || true
  if grep -q '"kind": "done"' "$OUT/probe_pk2.jsonl" 2>/dev/null; then
    touch "$OUT/probe_pk2.done"
  fi
fi

# Stage 3: complete grade128 n=64/arm if base is healthy
if [ "$BASE_OK" -eq 1 ]; then
  run_fair "grade128_cand_1000" 150 "$CAND_FULL" "${CG128[@]}" --seed 1000
  for s in 1010 1100 1110; do
    run_fair "grade128_base_$s" 150 ""           "${CG128[@]}" --seed "$s"
    run_fair "grade128_cand_$s" 150 "$CAND_FULL" "${CG128[@]}" --seed "$s"
  done
fi

# Stage 4: 2-pair alternating 256 b32 l16 ABBA (if room remains)
if [ "$BASE_OK" -eq 1 ]; then
  C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
  run_fair abba256_a1 220 ""           "${C256[@]}"
  run_fair abba256_b1 220 "$CAND_FULL" "${C256[@]}"
  run_fair abba256_b2 220 "$CAND_FULL" "${C256[@]}"
  run_fair abba256_a2 220 ""           "${C256[@]}"
fi

# Stage 5: smoke_352 (if room remains)
run_fair smoke_352_cand 150 "$CAND_FULL" --spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card || true

touch "$OUT/ALL_DONE"
echo "$(stamp) === rfn-bh-t2 v5 ALL_DONE BASE_OK=$BASE_OK ==="
