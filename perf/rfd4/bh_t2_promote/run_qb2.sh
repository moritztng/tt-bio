#!/usr/bin/env bash
# rfn-bh-t2-promote verification runner on qb2 (Blackhole p300c-dev).
# Compares OLD_BH (56 levers, BH_NORMAL_LEVERS - BH_T2_LEVERS) vs default BH_NORMAL_LEVERS (60 levers, env unset).
# Stages:
#   0. check_modes.py + shape-scoped ln_batch check (card-free)
#   1. 352 b4 normal vs --fast digest check (default env unset)
#   2. 2-pair alternating D-rfn-252 ABBA at 256 b32 l16 (a1,b1,b2,a2)
#   3. 2-pair alternating D-rfn-252 ABBA at 128 b128 l64 (a1,b1,b2,a2)
#   4. 2-pair alternating D-rfn-252 ABBA at 512 b4 (a1,b1,b2,a2)
#   5. Official binder grade legs: 128 b16 l16, seeds 1000/1010/1100/1110 (n=64/arm)
#   6. Optional 352 b4 base smoke (if room remains) + CIF finiteness + ABBA summary
# Never touches qb2:3 (clock-guard / cardblock-qb2-3).
set -euo pipefail

CARD="${1:-0}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2-promote"
ROOT="${ROOT:-$BASE_DIR/tree}"
OUT="${OUT:-$BASE_DIR/out_c${CARD}}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"
OWNER="rfn-bh-t2-promote"
BOOK_PY="/home/ttuser/spd/feed/book.py"
WIN_SEC="${WIN_SEC:-5400}"
WIN_NOTE="${WIN_NOTE:-rfn-bh-t2-promote 352/256/128/512 ABBA + grade128 n=64}"

mkdir -p "$OUT"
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

# Stage 0: card-free check_modes + OLD_BH export + shape-scoped ln_batch check
echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="
"$PY" "$ROOT/perf/rfd4/wh_pair_ws/check_modes.py" | tee "$OUT/check_modes.json"
OLD_BH="$("$PY" -c "
from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as TR
T.is_wormhole = lambda: False
TT.T2_LN_BATCH = None
TT.T2_LN_FUSED = None
assert TR.BH_T2_LEVERS == frozenset({'t2_ln_nogb', 't2_pk_mb4', 't2_rt_alias', 't2_pk_in1'})
assert 't2_retile_batch' not in TR.BH_NORMAL_LEVERS
assert 't2_lofi' not in TR.BH_NORMAL_LEVERS
with T.lever_scope(TR.BH_NORMAL_LEVERS):
    assert TT._t2_ln_batch_on(8, 12, 4, False, False, None, 0, None, 1330201, psig=2, batch=128, check_room=False, retile=4) is False
    assert TT._t2_ln_batch_on(8, 12, 4, False, False, None, 0, None, 1330201, psig=2, batch=32, check_room=False, retile=8) is False
    assert TT._t2_ln_batch_on(8, 12, 4, False, False, None, 0, None, 1330201, psig=2, batch=4, check_room=False, retile=11) is True
    assert TT._t2_ln_batch_on(8, 12, 4, False, False, None, 0, None, 1330201, psig=2, batch=4, check_room=False, retile=16) is True
print(','.join(sorted(TR.BH_NORMAL_LEVERS - TR.BH_T2_LEVERS)))
")"
OLD_BH_COUNT="$(echo "$OLD_BH" | tr ',' '\n' | wc -l)"
echo "$(stamp) [stage0] OLD_BH count=$OLD_BH_COUNT (default BH_NORMAL_LEVERS=60)"

# Wait for booking window + flock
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
  echo "$(stamp) === $OWNER exit rc=$rc; releasing booking $OWNER ==="
  python3 "$BOOK_PY" rm "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

room() {
  read -r _ END_CUR < <(win_bounds || echo "0 $END")
  [ $(( END_CUR - $(date +%s) - 90 )) -ge "$1" ]
}

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)
run_fair() {
  local label="$1" need_s="$2" fast="$3" levers="$4"; shift 4
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    read -r _ END_CUR < <(win_bounds || echo "0 $END")
    echo "$(stamp) [skip window] $label ($(( END_CUR - $(date +%s) - 90 ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  rm -rf "$dir"
  mkdir -p "$(dirname "$dir")"
  local extra=()
  if [ "$fast" = "1" ]; then
    extra+=(--fast)
  fi
  echo "$(stamp) [fair] $label fast=$fast levers=${levers:+<old56>}${levers:-<default60>}"
  local rc=0
  if [ -n "$levers" ]; then
    timeout -s INT -k 60 720 env TT_BIO_LEVERS="$levers" "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" "${FAIR_BASE[@]}" "${extra[@]}" "$@" --out "$dir" || rc=$?
  else
    timeout -s INT -k 60 720 env -u TT_BIO_LEVERS "$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py" "${FAIR_BASE[@]}" "${extra[@]}" "$@" --out "$dir" || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

# Stage 1: 352 b4 normal vs --fast digest check (default env unset)
C352=(--spec "$INP/pdl1-352.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair smoke_352_normal 150 0 "" "${C352[@]}"
run_fair smoke_352_fast   150 1 "" "${C352[@]}"

if [ -f "$OUT/smoke_352_normal.done" ] && [ -f "$OUT/smoke_352_fast.done" ]; then
  "$PY" - "$OUT/smoke_352_normal/runs.jsonl" "$OUT/smoke_352_fast/runs.jsonl" <<'PY' | tee "$OUT/fast_check_352.txt"
import json, sys
def med_digest(p):
    for ln in open(p):
        r = json.loads(ln)
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            return r.get("digest"), r.get("design_s"), r.get("aiclk_mhz")
    return None, None, None
dn, tn, cn = med_digest(sys.argv[1])
df, tf, cf = med_digest(sys.argv[2])
print(f"FAST_CHECK_352: normal={dn} ({tn}s @{cn}MHz) fast={df} ({tf}s @{cf}MHz) match={dn == df and dn is not None}")
if dn != df or dn is None:
    raise SystemExit("352 normal vs --fast digest mismatch")
PY
fi

# Stage 2: 2-pair alternating D-rfn-252 ABBA at 256 b32 l16 (shape-scoped ln_batch=False)
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 220 0 "$OLD_BH" "${C256[@]}"
run_fair abba256_b1 220 0 ""        "${C256[@]}"
run_fair abba256_b2 220 0 ""        "${C256[@]}"
run_fair abba256_a2 220 0 "$OLD_BH" "${C256[@]}"

# Stage 3: 2-pair alternating D-rfn-252 ABBA at 128 b128 l64 (shape-scoped ln_batch=False)
C128=(--spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba128_a1 240 0 "$OLD_BH" "${C128[@]}"
run_fair abba128_b1 240 0 ""        "${C128[@]}"
run_fair abba128_b2 240 0 ""        "${C128[@]}"
run_fair abba128_a2 240 0 "$OLD_BH" "${C128[@]}"

# Stage 4: 2-pair alternating D-rfn-252 ABBA at 512 b4 (shape-scoped ln_batch=True)
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 180 0 "$OLD_BH" "${C512[@]}"
run_fair abba512_b1 180 0 ""        "${C512[@]}"
run_fair abba512_b2 180 0 ""        "${C512[@]}"
run_fair abba512_a2 180 0 "$OLD_BH" "${C512[@]}"

# Stage 5: Official binder grade legs: 128 b16 l16, n=64/arm, OLD_BH (a-*) vs default BH_NORMAL_LEVERS (b-*)
CG128=(--spec "$INP/pdl1-128.yaml" --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
for s in 1000 1010 1100 1110; do
  run_fair "grade128/a-$s" 140 0 "$OLD_BH" "${CG128[@]}" --seed "$s"
  run_fair "grade128/b-$s" 140 0 ""        "${CG128[@]}" --seed "$s"
done

# Stage 6: Optional 352 b4 base smoke (for 352 A/B delta)
run_fair smoke_352_base 150 0 "$OLD_BH" "${C352[@]}" || true

# Stage 7: CIF finiteness + ABBA summary
"$PY" - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json, math, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])

def read_warm(p):
    f = out / p / "runs.jsonl"
    if not f.exists():
        return []
    rows = []
    for ln in open(f):
        r = json.loads(ln)
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            rows.append(r)
    return rows

for sh, prefix, legs in (
    ("256 b32", "abba256", ("a1", "b1", "b2", "a2")),
    ("128 b128", "abba128", ("a1", "b1", "b2", "a2")),
    ("512 b4", "abba512", ("a1", "b1", "b2", "a2")),
):
    a_legs = [read_warm(f"{prefix}_{x}") for x in legs if x.startswith("a")]
    b_legs = [read_warm(f"{prefix}_{x}") for x in legs if x.startswith("b")]
    a = [r for grp in a_legs for r in grp]
    b = [r for grp in b_legs for r in grp]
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
    print(f"{sh} (n={len(a)}v{len(b)}): raw A={ma:.3f}s B={mb:.3f}s ({100*(ma-mb)/ma:+.2f}%) "
          f"clk A={ca} B={cb} pwr A={pa} B={pb} | "
          f"@1350 A={ma1350:.3f}s B={mb1350:.3f}s ({100*(ma1350-mb1350)/ma1350:+.2f}%) | "
          f"digests A={[str(x.get('digest',''))[:12] for x in a]} B={[str(x.get('digest',''))[:12] for x in b]}")

# 352 b4 normal vs base (if present)
s_base = read_warm("smoke_352_base")
s_norm = read_warm("smoke_352_normal")
s_fast = read_warm("smoke_352_fast")
if s_norm:
    print(f"352 b4 normal: {s_norm[0]['design_s']:.3f}s @{s_norm[0].get('aiclk_mhz')}MHz dig={str(s_norm[0].get('digest',''))[:12]}")
if s_fast:
    print(f"352 b4 fast:   {s_fast[0]['design_s']:.3f}s @{s_fast[0].get('aiclk_mhz')}MHz dig={str(s_fast[0].get('digest',''))[:12]}")
if s_base:
    print(f"352 b4 base:   {s_base[0]['design_s']:.3f}s @{s_base[0].get('aiclk_mhz')}MHz dig={str(s_base[0].get('digest',''))[:12]}")

# CIF finiteness across all generated CIFs (exclude template inputs/*.cif which contain masked nan atoms)
cifs = [p for p in sorted(out.rglob("*.cif")) if "inputs" not in p.parts]
n_atoms = 0
n_nonfin = 0
n_zero = 0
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
