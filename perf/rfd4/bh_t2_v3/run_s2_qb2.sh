#!/usr/bin/env bash
# rfn-bh-t2-v3 Stage 1c (fine xp/lofi/lever micro-screen) + Stage 2 (3-pair alternating whole-design ABBA)
# + optional lofi probe & grade128 n=64 on qb2 (Blackhole p300c-dev).
# Avoids qb2:2 and qb2:3. Opt-in BH-only levers: t2_bh_v3 (+ existing t2_retile_batch, t2_lofi).
set -euo pipefail

CARD="${1:-0}"
OWNER="${OWNER:-rfn-bh-t2-v3-s2}"
WAIT_SECS="${WAIT_SECS:-5400}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2-v3"
ROOT="${ROOT:-$BASE_DIR/tree_s2}"
OUT="${OUT:-$BASE_DIR/out_s2_c${CARD}}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"
BOOK_PY="/home/ttuser/spd/feed/book.py"

mkdir -p "$OUT"
rm -f "$OUT/ALL_DONE"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1200}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
win_bounds() {
  awk -v o="$OWNER" '$3==o {print $1, $2; exit}' /home/ttuser/spd/feed/windows.tsv 2>/dev/null || true
}

# Stage 0: card-free check_modes + pytest + lever export
echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="
TT_VISIBLE_DEVICES="" "$PY" "$ROOT/perf/rfd4/wh_pair_ws/check_modes.py" 2>&1 | tee "$OUT/check_modes.txt"
TT_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  -k 'not test_compute_and_reader_kernel_invariants' \
  "$ROOT/tests/test_rfd4_bh_t2.py" \
  "$ROOT/tests/test_rfd4_bh_t2_v3.py" \
  "$ROOT/tests/test_rfd4_wh_t2.py" \
  "$ROOT/tests/test_tuning_flag_docs.py" \
  2>&1 | tee "$OUT/pytest_cpu.txt"

eval "$("$PY" -c "
from tt_bio.rfd4 import trunk as TR
from tt_bio import tenstorrent as T
for name in ('t2_bh_v3', 't2_retile_batch', 't2_lofi'):
    assert name in T.LEVERS and name in T.UNGRADED_LEVERS and name in TR.TRAIN_DROPS
    assert name not in TR.BH_NORMAL_LEVERS and name not in TR.BH_FAST_LEVERS
for name in ('t2_bh_v3', 't2_lofi'):
    assert name not in TR.WH_NORMAL_LEVERS and name not in TR.WH_FAST_LEVERS
base = sorted(TR.BH_NORMAL_LEVERS)
c_be = sorted(TR.BH_NORMAL_LEVERS | {'t2_bh_v3', 't2_retile_batch'})
c_v3 = sorted(TR.BH_NORMAL_LEVERS | {'t2_bh_v3'})
c_lofi = sorted(TR.BH_NORMAL_LEVERS | {'t2_bh_v3', 't2_retile_batch', 't2_lofi'})
print(f'BASE_N={len(base)}')
print('BASE_BH=' + ','.join(base))
print('CAND_BE=' + ','.join(c_be))
print('CAND_V3=' + ','.join(c_v3))
print('CAND_LOFI=' + ','.join(c_lofi))
")"
echo "$(stamp) [stage0] BASE_N=$BASE_N (t2_bh_v3 verified opt-in only)"

while true; do
  read -r START END < <(win_bounds || echo "0 0")
  if [ "${END:-0}" -eq 0 ]; then
    echo "$(stamp) ERROR: no booking for $OWNER in windows.tsv" >&2
    exit 1
  fi
  NOW="$(date +%s)"
  if [ "$NOW" -ge "$(( END - 180 ))" ]; then
    echo "$(stamp) ERROR: booking nearly ended (now=$NOW end=$END)" >&2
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
    python3 "$BOOK_PY" add "$OWNER" "$CARD" "$WAIT_SECS" --note "rfn-bh-t2-v3 Stage 1c + Stage 2 3-pair ABBA" >/dev/null 2>&1 || true
    echo "$(stamp) waiting $(( START - NOW ))s for booking start ($START..$END)"
  fi
  sleep 20
done

cleanup() {
  local rc=$?
  echo "$(stamp) === $OWNER exit rc=$rc; releasing booking $OWNER ==="
  python3 "$BOOK_PY" rm "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

room() {
  read -r _ END_CUR < <(win_bounds || echo "0 $END")
  [ $(( END_CUR - $(date +%s) - 90 )) -ge "$1" ]
}

# Stage 1c: focused fine screen (xp=1,2,3,4, rt, lofi, and real lever verification)
for sh in 512x4 256x32 128x128; do
  if [ -f "$OUT/s1c_${sh}.done" ]; then
    echo "$(stamp) [skip done] s1c_${sh}"
    continue
  fi
  if ! room 300; then
    echo "$(stamp) [skip window] s1c_${sh}"
    break
  fi
  rm -f "$OUT/s1c_${sh}.jsonl"
  echo "$(stamp) [s1c] $sh start"
  timeout -s INT -k 30 600 "$PY" "$ROOT/perf/rfd4/bh_t2_v3/screen_bh_t2_v3.py" \
    --shape "$sh" --suite fine --reps 10 --rounds 3 --out "$OUT/s1c_${sh}.jsonl"
  touch "$OUT/s1c_${sh}.done"
  echo "$(stamp) [s1c] $sh done"
done

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)
run_fair() {
  local label="$1" need_s="$2" tag="$3" levers="$4"; shift 4
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    read -r _ END_CUR < <(win_bounds || echo "0 $END")
    echo "$(stamp) [skip window] $label ($(( END_CUR - $(date +%s) - 90 ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  rm -rf "$dir"
  mkdir -p "$(dirname "$dir")"
  echo "$(stamp) [fair] $label tag=$tag need=${need_s}s"
  local rc=0
  timeout -s INT -k 60 660 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" \
    "${FAIR_BASE[@]}" "$@" --out "$dir" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1010 --heads-on-card)
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)

# Stage 2: Bit-exact 3-pair alternating whole-design ABBA (first 2 pairs across all 3 shapes, then 3rd pair)
run_fair abba512_a1 160 base    "$BASE_BH" "${C512[@]}"
run_fair abba512_b1 160 cand_be "$CAND_BE" "${C512[@]}"
run_fair abba512_b2 160 cand_be "$CAND_BE" "${C512[@]}"
run_fair abba512_a2 160 base    "$BASE_BH" "${C512[@]}"

run_fair abba256_a1 240 base    "$BASE_BH" "${C256[@]}"
run_fair abba256_b1 240 cand_be "$CAND_BE" "${C256[@]}"
run_fair abba256_b2 240 cand_be "$CAND_BE" "${C256[@]}"
run_fair abba256_a2 240 base    "$BASE_BH" "${C256[@]}"

run_fair abba128_a1 260 base    "$BASE_BH" "${C128[@]}"
run_fair abba128_b1 260 cand_be "$CAND_BE" "${C128[@]}"
run_fair abba128_b2 260 cand_be "$CAND_BE" "${C128[@]}"
run_fair abba128_a2 260 base    "$BASE_BH" "${C128[@]}"

run_fair abba512_a3 160 base    "$BASE_BH" "${C512[@]}"
run_fair abba512_b3 160 cand_be "$CAND_BE" "${C512[@]}"

run_fair abba256_a3 240 base    "$BASE_BH" "${C256[@]}"
run_fair abba256_b3 240 cand_be "$CAND_BE" "${C256[@]}"

run_fair abba128_a3 260 base    "$BASE_BH" "${C128[@]}"
run_fair abba128_b3 260 cand_be "$CAND_BE" "${C128[@]}"

# Stage 3: Non-bit-exact lofi probe (t2_bh_v3 + t2_retile_batch + t2_lofi) if window permits
run_fair lofi512_c1 160 cand_lofi "$CAND_LOFI" "${C512[@]}"
run_fair lofi512_a1 160 base      "$BASE_BH"   "${C512[@]}"
run_fair lofi256_c1 240 cand_lofi "$CAND_LOFI" "${C256[@]}"
run_fair lofi256_a1 240 base      "$BASE_BH"   "${C256[@]}"
run_fair lofi128_c1 260 cand_lofi "$CAND_LOFI" "${C128[@]}"
run_fair lofi128_a1 260 base      "$BASE_BH"   "${C128[@]}"

# Summary + CIF check
"$PY" - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json, math, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])

def read_warm(p):
    f = out / p / "runs.jsonl"
    if not f.exists():
        return []
    return [r for r in (json.loads(ln) for ln in open(f)) if r.get("kind") == "warm" and r.get("phase") == "measure"]

for sh, prefix, legs in (
    ("512 b4",   "abba512", ("a1", "b1", "b2", "a2", "a3", "b3")),
    ("256 b32",  "abba256", ("a1", "b1", "b2", "a2", "a3", "b3")),
    ("128 b128", "abba128", ("a1", "b1", "b2", "a2", "a3", "b3")),
):
    a = [r for x in legs if x.startswith("a") for r in read_warm(f"{prefix}_{x}")]
    b = [r for x in legs if x.startswith("b") for r in read_warm(f"{prefix}_{x}")]
    if not a or not b:
        print(f"{sh}: incomplete A={len(a)} B={len(b)}")
        continue
    da = [x["design_s"] for x in a]
    db = [x["design_s"] for x in b]
    ca = [x.get("aiclk_mhz", 0) for x in a]
    cb = [x.get("aiclk_mhz", 0) for x in b]
    pa = [x.get("power_w", 0) for x in a]
    pb = [x.get("power_w", 0) for x in b]
    a1350 = [x["design_s"] * x.get("aiclk_mhz", 0) / 1350.0 for x in a]
    b1350 = [x["design_s"] * x.get("aiclk_mhz", 0) / 1350.0 for x in b]
    ma, mb = statistics.mean(da), statistics.mean(db)
    ma1350, mb1350 = statistics.mean(a1350), statistics.mean(b1350)
    diga = [str(x.get("digest", ""))[:12] for x in a]
    digb = [str(x.get("digest", ""))[:12] for x in b]
    eq = (len(set(diga)) == 1 and diga == digb)
    print(f"{sh} (n={len(a)}v{len(b)}): raw A={ma:.4f}s B={mb:.4f}s ({100*(ma-mb)/ma:+.2f}%) "
          f"clk A={ca} B={cb} pwr A={pa} B={pb} | "
          f"@1350 A={ma1350:.4f}s B={mb1350:.4f}s ({100*(ma1350-mb1350)/ma1350:+.2f}%) | "
          f"bit_eq={eq} digA={diga} digB={digb}")

for sh, prefix in (("512 b4", "lofi512"), ("256 b32", "lofi256"), ("128 b128", "lofi128")):
    a = read_warm(f"{prefix}_a1")
    c = read_warm(f"{prefix}_c1")
    if a and c:
        da, dc = a[0]["design_s"], c[0]["design_s"]
        ca, cc = a[0].get("aiclk_mhz", 0), c[0].get("aiclk_mhz", 0)
        pa, pc = a[0].get("power_w", 0), c[0].get("power_w", 0)
        a1350, c1350 = da * ca / 1350.0, dc * cc / 1350.0
        print(f"LOFI {sh}: raw A={da:.4f}s C={dc:.4f}s ({100*(da-dc)/da:+.2f}%) "
              f"clk A={ca} C={cc} pwr A={pa} C={pc} | "
              f"@1350 A={a1350:.4f}s C={c1350:.4f}s ({100*(a1350-c1350)/a1350:+.2f}%)")

cifs = [p for p in sorted(out.rglob("*.cif")) if "inputs" not in p.parts]
n_atoms = n_nonfin = n_zero = 0
for p in cifs:
    lines = p.read_text().splitlines()
    hdr = [l.strip() for l in lines if l.startswith("_atom_site.")]
    ix = {h: i for i, h in enumerate(hdr)}
    if not ix:
        n_zero += 1
        continue
    cnt = 0
    for l in lines:
        if l.startswith("ATOM ") or l.startswith("HETATM "):
            a = l.split()
            cnt += 1
            for col in ("_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z"):
                if not math.isfinite(float(a[ix[col]])):
                    n_nonfin += 1
    n_atoms += cnt
    if cnt == 0:
        n_zero += 1
print(f"CIFS: total={len(cifs)} atoms={n_atoms} nonfinite={n_nonfin} zero_atom={n_zero}")
if n_nonfin or n_zero:
    raise SystemExit(f"CIF finiteness FAILED: nonfinite={n_nonfin} zero_atom={n_zero}")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
