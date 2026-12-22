#!/usr/bin/env bash
# rfn-bh-t2-v2 Stage 1c (128x128) + Stage 2 full-model ABBA + grade128 n=64 on qb2 (Blackhole p300c-dev).
# Booking-safe: checks remaining window time before every leg and never overruns windows.tsv.
# Shape-specific candidates from verified s1c_512x4 and s1c_256x32 (AICLK 1350.0 MHz):
#   512 b4:  t2_pk_in2 + t2_z8_fpu  (m4_pk2_lnb1_z8off, 4.9489 vs 5.2282 ms, -5.34%; no rt)
#   256 b32: t2_pk_all              (m4_pk1_lnb1,       9.7116 vs 10.9033 ms, -10.93%; no z8off/pk2/rt)
#   128 b128: dynamically picked from s1c_128x128 among m4_pk1_lnb1 / m4_pk2_lnb1 / z8off variants
#   grade128: CAND_512 (exercises t2_z8_fpu on 128 b16 plain T2)
set -euo pipefail

CARD="${1:-0}"
OWNER="${OWNER:-rfn-bh-t2-v2-s2}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2-v2"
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

# Stage 0: card-free check_modes + export BASE_BH / CAND_512 / CAND_256 / CAND_128
echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="
"$PY" "$ROOT/perf/rfd4/wh_pair_ws/check_modes.py" | tee "$OUT/check_modes.json"
eval "$("$PY" -c "
from tt_bio.rfd4 import trunk as TR
from tt_bio import tenstorrent as T
for name in ('t2_pk_in2', 't2_z8_fpu', 't2_pk_all'):
    assert name in T.LEVERS
    assert name not in TR.BH_NORMAL_LEVERS
    assert name not in TR.BH_FAST_LEVERS
    assert name not in TR.WH_NORMAL_LEVERS
base = sorted(TR.BH_NORMAL_LEVERS)
c512 = sorted(TR.BH_NORMAL_LEVERS | {'t2_pk_in2', 't2_z8_fpu'})
c256 = sorted(TR.BH_NORMAL_LEVERS | {'t2_pk_all'})
c128 = sorted(TR.BH_NORMAL_LEVERS | {'t2_pk_all'})
print(f'BASE_N={len(base)}')
print('BASE_BH=' + ','.join(base))
print('CAND_512=' + ','.join(c512))
print('CAND_256=' + ','.join(c256))
print('CAND_128=' + ','.join(c128))
")"
echo "$(stamp) [stage0] BASE_N=$BASE_N (opt-in levers verified absent from defaults)"

# Wait for booking window + flock
while true; do
  read -r START END < <(win_bounds || echo "0 0")
  if [ "${END:-0}" -eq 0 ]; then
    echo "$(stamp) ERROR: no booking for $OWNER in windows.tsv" >&2
    exit 1
  fi
  NOW="$(date +%s)"
  if [ "$NOW" -ge "$(( END - 120 ))" ]; then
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

# Stage 1: Focused Stage 1c micro-screen (skips already-done 512x4 and 256x32)
for sh in 512x4 256x32 128x128; do
  if [ -f "$OUT/s1c_${sh}.done" ]; then
    echo "$(stamp) [skip done] s1c_${sh}"
    continue
  fi
  if ! room 360; then
    echo "$(stamp) [skip window] s1c_${sh}"
    break
  fi
  rm -f "$OUT/s1c_${sh}.jsonl"
  echo "$(stamp) [s1c] $sh start"
  timeout -s INT -k 30 480 "$PY" "$ROOT/perf/rfd4/bh_t2_v2/screen_s1b.py" \
    --focused --shape "$sh" --reps 8 --rounds 3 --out "$OUT/s1c_${sh}.jsonl"
  touch "$OUT/s1c_${sh}.done"
  echo "$(stamp) [s1c] $sh done"
done

# Dynamically pick CAND_128 from s1c_128x128
if [ -f "$OUT/s1c_128x128.jsonl" ]; then
  eval "$("$PY" - "$OUT/s1c_128x128.jsonl" "$BASE_BH" <<'PY'
import json, sys
meds = {}
for ln in open(sys.argv[1]):
    r = json.loads(ln)
    if r.get("kind") == "summary":
        meds[r["arm"]] = r["ms_1350"] or r["ms_med"]
arm_map = {
    "m4_pk1_lnb1": ["t2_pk_all"],
    "m4_pk2_lnb1": ["t2_pk_all", "t2_pk_in2"],
    "m4_pk1_lnb1_z8off": ["t2_pk_all", "t2_z8_fpu"],
    "m4_pk2_lnb1_z8off": ["t2_pk_all", "t2_pk_in2", "t2_z8_fpu"],
    "cur_z8off": ["t2_z8_fpu"],
}
cands = [(meds[a], a, arm_map[a]) for a in arm_map if a in meds]
if cands:
    best_ms, best_arm, extra = min(cands)
    base_ms = meds.get("cur_m2_pk2_gb", 0.0)
    full = sorted(set(sys.argv[2].split(",")) | set(extra))
    print(f"PICK_128_ARM={best_arm}")
    print(f"PICK_128_MS={best_ms:.4f}")
    print(f"BASE_128_MS={base_ms:.4f}")
    print("CAND_128=" + ",".join(full))
PY
)"
  echo "$(stamp) [pick] 128x128 winner=${PICK_128_ARM:-default} (${PICK_128_MS:-?} vs base ${BASE_128_MS:-?} ms)"
fi
echo "$(stamp) [cfg] CAND_512=t2_pk_in2,t2_z8_fpu | CAND_256=t2_pk_all | CAND_128=${PICK_128_ARM:-t2_pk_all}"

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

C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1010 --heads-on-card)
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)

# Stage 2: First 2 pairs on all three shapes (guarantees clean 2v2 across all G2 shapes)
run_fair abba256_a1 280 base "$BASE_BH"  "${C256[@]}"
run_fair abba256_b1 280 cand "$CAND_256" "${C256[@]}"
run_fair abba256_b2 280 cand "$CAND_256" "${C256[@]}"
run_fair abba256_a2 280 base "$BASE_BH"  "${C256[@]}"

run_fair abba512_a1 180 base "$BASE_BH"  "${C512[@]}"
run_fair abba512_b1 180 cand "$CAND_512" "${C512[@]}"
run_fair abba512_b2 180 cand "$CAND_512" "${C512[@]}"
run_fair abba512_a2 180 base "$BASE_BH"  "${C512[@]}"

run_fair abba128_a1 320 base "$BASE_BH"  "${C128[@]}"
run_fair abba128_b1 320 cand "$CAND_128" "${C128[@]}"
run_fair abba128_b2 320 cand "$CAND_128" "${C128[@]}"
run_fair abba128_a2 320 base "$BASE_BH"  "${C128[@]}"

# Stage 3: Official grade128 n=64/arm (directly exercises t2_z8_fpu on 128 b16 plain T2)
CG128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
for s in 1000 1010 1100 1110; do
  run_fair "grade128/a-$s" 130 base "$BASE_BH"  "${CG128[@]}" --seed "$s"
  run_fair "grade128/b-$s" 130 cand "$CAND_512" "${CG128[@]}" --seed "$s"
done

# Stage 4: 3rd pair on 256 b32, 512 b4, and 128 b128
run_fair abba256_a3 280 base "$BASE_BH"  "${C256[@]}"
run_fair abba256_b3 280 cand "$CAND_256" "${C256[@]}"

run_fair abba512_a3 180 base "$BASE_BH"  "${C512[@]}"
run_fair abba512_b3 180 cand "$CAND_512" "${C512[@]}"

run_fair abba128_a3 320 base "$BASE_BH"  "${C128[@]}"
run_fair abba128_b3 320 cand "$CAND_128" "${C128[@]}"

# Stage 5: CIF finiteness + ABBA summary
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
    ("256 b32",  "abba256", ("a1", "b1", "b2", "a2", "a3", "b3")),
    ("512 b4",   "abba512", ("a1", "b1", "b2", "a2", "a3", "b3")),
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
    print(f"{sh} (n={len(a)}v{len(b)}): raw A={ma:.4f}s B={mb:.4f}s ({100*(ma-mb)/ma:+.2f}%) "
          f"clk A={ca} B={cb} pwr A={pa} B={pb} | "
          f"@1350 A={ma1350:.4f}s B={mb1350:.4f}s ({100*(ma1350-mb1350)/ma1350:+.2f}%) | "
          f"digests A={[str(x.get('digest',''))[:12] for x in a]} B={[str(x.get('digest',''))[:12] for x in b]}")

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
