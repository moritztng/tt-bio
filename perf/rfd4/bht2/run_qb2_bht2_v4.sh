#!/usr/bin/env bash
# rfn-bh-t2 Phase 2D runner on qb2 (Blackhole p300c-dev).
# Stage 1: quick 512x4 probe checking pk_in=1 vs pk_in=2 under ln_batch=True, no_gb, rt_alias, drop_var.
# Stage 2: 3-pair alternating D-rfn-252 single-chip ABBA at 512 b4 (a1,b1,b2,a2,a3,b3).
# Stage 3: official grade128 (128 b16 l16, seeds 1000/1010/1100/1110, n=64/arm, --heads-on-card).
# Stage 4: 2-pair alternating 256 b32 l16 ABBA (if room remains).
# Stage 5: smoke_352 (352 b4 cand arm, if room remains).
# Dynamically tracks windows.tsv + pulls forward via book.py add; releases booking on exit.
# Never touches qb2:3 (clock-guard).
set -euo pipefail

CARD="${1:-2}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2"
ROOT="${ROOT:-$BASE_DIR/tree}"
OUT="${OUT:-$BASE_DIR/out_v4_c${CARD}}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"
OWNER="rfn-bh-t2"
BOOK_PY="/home/ttuser/spd/feed/book.py"
WIN_SEC="${WIN_SEC:-2400}"
WIN_NOTE="${WIN_NOTE:-rfn-bh-t2 v4 pk2 probe + 3-pair 512 ABBA + grade128 n=64 + 256 ABBA}"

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

echo "$(stamp) === rfn-bh-t2 v4 waiter start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="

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
  echo "$(stamp) === rfn-bh-t2 v4 exit rc=$rc; releasing booking $OWNER ==="
  python3 "$BOOK_PY" rm "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

room() {
  read -r _ END_CUR < <(win_bounds || echo "0 $END")
  [ $(( END_CUR - $(date +%s) - 90 )) -ge "$1" ]
}

# Stage 1: quick pk_in=1 vs pk_in=2 probe on 512x4
if [ ! -f "$OUT/probe_pk2.done" ] && room 180; then
  rm -f "$OUT/probe_pk2.jsonl"
  echo "$(stamp) [stage1] t2pk_probe_pk2.py"
  timeout -s INT -k 30 300 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bht2/t2pk_probe_pk2.py" \
    --reps 12 --rounds 4 --out "$OUT/probe_pk2.jsonl" || true
  if grep -q '"kind": "done"' "$OUT/probe_pk2.jsonl" 2>/dev/null; then
    touch "$OUT/probe_pk2.done"
  fi
fi

CAND_EXTRA="$("$PY" - "$OUT/probe_pk2.jsonl" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
default = "t2_ln_nogb,t2_pk_mb4,t2_rt_alias,t2_pk_in1"
if not p.exists():
    print(default); raise SystemExit
rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
sub = {r["arm"]: r for r in rows if r.get("kind") == "summary"}
for k, r in sorted(sub.items(), key=lambda kv: kv[1]["ms_med"]):
    print(f"PROBE {k:<24s} cb={r['cb_bytes']:>9,} ms={r['ms_med']:7.4f} d={r['delta_ms']:+7.4f} ({r['delta_pct']:+5.2f}%) clk={r['aiclk_med']}", file=sys.stderr)
a1 = sub.get("m4_pk1_lnb1_alias")
a2 = sub.get("m4_pk2_lnb1_alias")
if a1 and a2 and a2.get("aiclk_med", 0) >= 1200 and a1.get("aiclk_med", 0) >= 1200 and (a1["ms_med"] - a2["ms_med"]) >= 0.05:
    print("PICKED=m4_pk2_lnb1_alias", file=sys.stderr)
    print("t2_ln_nogb,t2_pk_mb4,t2_rt_alias")
else:
    print("PICKED=m4_pk1_lnb1_alias", file=sys.stderr)
    print(default)
PY
)"
echo "$(stamp) [stage1] CAND_EXTRA=$CAND_EXTRA"
echo "$CAND_EXTRA" > "$OUT/cand_extra.txt"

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

# Stage 2: 3-pair alternating D-rfn-252 single-chip ABBA at 512 b4
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 180 ""           "${C512[@]}"
run_fair abba512_b1 180 "$CAND_FULL" "${C512[@]}"
run_fair abba512_b2 180 "$CAND_FULL" "${C512[@]}"
run_fair abba512_a2 180 ""           "${C512[@]}"
run_fair abba512_a3 180 ""           "${C512[@]}"
run_fair abba512_b3 180 "$CAND_FULL" "${C512[@]}"

# Stage 3: official grade128 (n=64/arm, 128 b16 l16, seeds 1000/1010/1100/1110)
CG128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
for s in 1000 1010 1100 1110; do
  run_fair "grade128_base_$s" 150 ""           "${CG128[@]}" --seed "$s"
  run_fair "grade128_cand_$s" 150 "$CAND_FULL" "${CG128[@]}" --seed "$s"
done

# Stage 4: 2-pair alternating 256 b32 l16 ABBA (if room remains)
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 220 ""           "${C256[@]}"
run_fair abba256_b1 220 "$CAND_FULL" "${C256[@]}"
run_fair abba256_b2 220 "$CAND_FULL" "${C256[@]}"
run_fair abba256_a2 220 ""           "${C256[@]}"

# Stage 5: smoke_352 (if room remains)
run_fair smoke_352_cand 150 "$CAND_FULL" --spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card || true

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

for sh, prefix, legs in (
    ("512 b4", "abba512", ("a1", "b1", "b2", "a2", "a3", "b3")),
    ("256 b32", "abba256", ("a1", "b1", "b2", "a2")),
):
    a = [read_leg(f"{prefix}_{x}") for x in legs if x.startswith("a")]
    b = [read_leg(f"{prefix}_{x}") for x in legs if x.startswith("b")]
    a = [x for x in a if x]; b = [x for x in b if x]
    if not a or not b:
        print(f"{sh}: incomplete A={len(a)} B={len(b)}")
        continue
    da = [x["design_s"] for x in a]; db = [x["design_s"] for x in b]
    ca = [x.get("aiclk_mhz", 0) for x in a]; cb = [x.get("aiclk_mhz", 0) for x in b]
    pa = [x.get("power_w", 0) for x in a]; pb = [x.get("power_w", 0) for x in b]
    a1350 = [x["design_s"] * x.get("aiclk_mhz", 0) / 1350.0 for x in a]
    b1350 = [x["design_s"] * x.get("aiclk_mhz", 0) / 1350.0 for x in b]
    ma, mb = statistics.mean(da), statistics.mean(db)
    ma1350, mb1350 = statistics.mean(a1350), statistics.mean(b1350)
    print(f"{sh} (n={len(a)}v{len(b)}): raw A={ma:.3f}s B={mb:.3f}s ({100*(ma-mb)/ma:+.2f}%) clk A={ca} B={cb} pwr A={pa} B={pb} | @1350 A={ma1350:.3f}s B={mb1350:.3f}s ({100*(ma1350-mb1350)/ma1350:+.2f}%) | digests A={[x.get('digest','')[:12] for x in a]} B={[x.get('digest','')[:12] for x in b]}")
PY

touch "$OUT/ALL_DONE"
echo "$(stamp) === rfn-bh-t2 v4 ALL_DONE ==="
