#!/usr/bin/env bash
# rfn-bh-t2 Phase 2 runner on qb2:0 (Blackhole p300c-dev).
# Stage 1: standalone t2pk screen across 512x4, 256x32, 128x128 (parity + interleaved timing + AICLK).
# Stage 2: D-rfn-252 alternating single-chip ABBA at 512 b4 (base vs best candidate), then 256 b32 if room.
# Releases booking on exit. Never touches qb2:2 (rfn-bh-floor 19:22Z-19:47Z) or qb2:3 (clock-guard).
set -euo pipefail

CARD="${1:-0}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2"
ROOT="${ROOT:-$BASE_DIR/tree}"
OUT="${OUT:-$BASE_DIR/out_c${CARD}}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"
OWNER="rfn-bh-t2"
BOOK_PY="/home/ttuser/spd/feed/book.py"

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
echo "$(stamp) === rfn-bh-t2 waiter start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="

# Wait until our booking starts (re-reading windows.tsv for exact START/END).
while true; do
  line="$(awk -v o="$OWNER" '$3==o {print; exit}' /home/ttuser/spd/feed/windows.tsv 2>/dev/null || true)"
  if [ -z "$line" ]; then
    echo "$(stamp) ERROR: no booking for $OWNER in windows.tsv" >&2
    exit 1
  fi
  START="$(echo "$line" | awk '{print $1}')"
  END="$(echo "$line" | awk '{print $2}')"
  NOW="$(date +%s)"
  if [ "$NOW" -ge "$END" ]; then
    echo "$(stamp) ERROR: booking already ended (now=$NOW end=$END)" >&2
    exit 1
  fi
  if [ "$NOW" -ge "$START" ]; then
    break
  fi
  wait_s=$(( START - NOW ))
  echo "$(stamp) waiting ${wait_s}s for booking start ($START..$END)"
  if [ "$wait_s" -gt 60 ]; then sleep 60; else sleep "$wait_s"; fi
done

LOCK="/home/ttuser/spd_qb2_chip${CARD}.lock"
exec 9>"$LOCK"
flock -w 300 9 || { echo "$(stamp) ERROR: flock timeout on $LOCK" >&2; exit 75; }

cleanup() {
  local rc=$?
  echo "$(stamp) === rfn-bh-t2 exit rc=$rc; releasing booking $OWNER ==="
  python3 "$BOOK_PY" rm "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

DEADLINE=$(( END - 90 ))
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === rfn-bh-t2 ACTIVE on card=$CARD window=${START}..${END} deadline=${DEADLINE} ==="

# Stage 1: standalone t2pk screen
if [ ! -f "$OUT/screen.done" ]; then
  rm -f "$OUT/screen.jsonl"
  echo "$(stamp) [stage1] t2pk_screen_bh.py"
  timeout -s INT -k 30 900 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bht2/t2pk_screen_bh.py" \
    --shapes "512x4,256x32,128x128" --reps 12 --rounds 3 --out "$OUT/screen.jsonl"
  touch "$OUT/screen.done"
fi

# Print Stage 1 summary and choose best candidate lever set for Stage 2 ABBA.
CAND_EXTRA="$("$PY" - "$OUT/screen.jsonl" <<'PY'
import json, sys
rows = [json.loads(ln) for ln in open(sys.argv[1]) if ln.strip()]
for sh in ("512x4", "256x32", "128x128"):
    sub = [r for r in rows if r.get("kind") == "summary" and r.get("shape") == sh]
    if not sub:
        continue
    print(f"SCREEN {sh}:", file=sys.stderr)
    for r in sorted(sub, key=lambda x: x["ms_med"]):
        print(f"  {r['arm']:<28s} cb={r['cb_bytes']:>9,} ms={r['ms_med']:7.4f} d={r['delta_ms']:+7.4f} ({r['delta_pct']:+5.2f}%) sd={r['delta_sd']:+7.4f} clk={r['aiclk_med']}", file=sys.stderr)
s512 = [r for r in rows if r.get("kind") == "summary" and r.get("shape") == "512x4" and "alias" not in r["arm"]]
best = min(s512, key=lambda x: x["ms_med"])["arm"] if s512 else "m2_pk2_nogb_rt"
print(f"BEST_512_NOALIAS={best}", file=sys.stderr)
if best.startswith("m4_"):
    print("t2_ln_nogb,t2_retile_batch,t2_pk_mb4")
else:
    print("t2_ln_nogb,t2_retile_batch")
PY
)"
echo "$(stamp) [stage1] selected CAND_EXTRA=$CAND_EXTRA"

CAND_FULL="$("$PY" -c "
from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS
extra = [x for x in '$CAND_EXTRA'.split(',') if x]
print(','.join(sorted(BH_NORMAL_LEVERS | set(extra))))
")"
echo "$(stamp) [stage2] CAND_FULL count=$(echo "$CAND_FULL" | tr ',' '\n' | wc -l)"

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)
run_fair() {
  local label="$1" need_s="$2" levers="$3"; shift 3
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    echo "$(stamp) [skip window] $label ($(( DEADLINE - $(date +%s) ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  rm -rf "$dir"
  echo "$(stamp) [fair] $label levers=${levers:+<cand>}${levers:-<default>}"
  local rc=0
  if [ -n "$levers" ]; then
    timeout -s INT -k 60 900 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" "${FAIR_BASE[@]}" "$@" --out "$dir" || rc=$?
  else
    timeout -s INT -k 60 900 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" "${FAIR_BASE[@]}" "$@" --out "$dir" || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

# Stage 2A: D-rfn-252 alternating single-chip ABBA at 512 b4
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 220 ""           "${C512[@]}"
run_fair abba512_b1 220 "$CAND_FULL" "${C512[@]}"
run_fair abba512_b2 220 "$CAND_FULL" "${C512[@]}"
run_fair abba512_a2 220 ""           "${C512[@]}"

# Stage 2B: if m4 was selected and room left, also test m2 (no mb4) vs base; else test 256 b32 ABBA.
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 280 ""           "${C256[@]}"
run_fair abba256_b1 280 "$CAND_FULL" "${C256[@]}"
run_fair abba256_b2 280 "$CAND_FULL" "${C256[@]}"
run_fair abba256_a2 280 ""           "${C256[@]}"

# Summary
"$PY" - "$OUT" <<'PY'
import json, sys, statistics
from pathlib import Path
out = Path(sys.argv[1])
def read_leg(p):
    f = out / p / "runs.jsonl"
    if not f.exists():
        return None
    for ln in open(f):
        r = json.loads(ln)
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            return r
    return None

for sh, B, prefix in (("512 b4", 4, "abba512"), ("256 b32", 32, "abba256")):
    a1, b1, b2, a2 = [read_leg(f"{prefix}_{x}") for x in ("a1", "b1", "b2", "a2")]
    if not all([a1, b1, b2, a2]):
        print(f"{sh}: incomplete ({[bool(x) for x in (a1, b1, b2, a2)]})")
        continue
    da = [x["design_s"] for x in (a1, a2)]
    db = [x["design_s"] for x in (b1, b2)]
    ca = [x.get("aiclk_mhz", 0) for x in (a1, a2)]
    cb = [x.get("aiclk_mhz", 0) for x in (b1, b2)]
    def at1350(x):
        c = x.get("aiclk_mhz") or 0
        return x["design_s"] * (c / 1350.0) if c > 0 else 0.0
    a1350 = [at1350(x) for x in (a1, a2)]
    b1350 = [at1350(x) for x in (b1, b2)]
    ma, mb = statistics.mean(da), statistics.mean(db)
    ma1350, mb1350 = statistics.mean(a1350), statistics.mean(b1350)
    print(f"{sh}: raw A={ma:.3f}s B={mb:.3f}s ({100*(ma-mb)/ma:+.2f}%) clk A={ca} B={cb} | @1350 A={ma1350:.3f}s B={mb1350:.3f}s ({100*(ma1350-mb1350)/ma1350:+.2f}%) | digests A={[a1.get('digest'), a2.get('digest')]} B={[b1.get('digest'), b2.get('digest')]}")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === rfn-bh-t2 ALLDONE ==="
