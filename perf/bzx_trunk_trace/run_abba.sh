#!/usr/bin/env bash
set -euo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT="$WT/perf/bzx_trunk_trace"
cd "$WT"
export TT_VISIBLE_DEVICES=3
export TT_BIO_LEASE_CARDS=3
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

echo "=== ABBA START $(date -Is) host=$(hostname) card=3 load=$(cat /proc/loadavg) ==="

is_clean_json() {
  local p="$1"
  [ -s "$p" ] || return 1
  "$PY" - "$p" << "PY"
import json, sys, statistics
p = sys.argv[1]
d = json.loads(open(p).read())
ab = d.get("ab_attr_s", {})
on_s, off_s = ab.get("on", []), ab.get("off", [])
folds = d.get("folds", [])
if len(on_s) < 6 or len(off_s) < 6 or len(folds) < 12:
    sys.exit(1)
clks = [f["aiclk"]["median"] for f in folds if f.get("aiclk", {}).get("median")]
cmins = [f["aiclk"]["min"] for f in folds if f.get("aiclk", {}).get("min")]
loads = [float(f["loadavg"][0]) for f in folds]
cifs = {tuple(f["cif_sha256"].values()) for f in folds}
ok = (len(clks) == len(folds)) and (min(clks) >= 1300) and (max(loads) < 2.5) and (len(cifs) == 1)
print(f"CHECK {p}: ok={ok} n={len(on_s)} max_load={max(loads):.2f} clk_med_min={min(clks) if clks else None} clk_abs_min={min(cmins) if cmins else None} unique_cifs={len(cifs)}")
sys.exit(0 if ok else 1)
PY
}

run_leg() {
  local name="$1"
  local attr="$2"
  local json="$OUT/${name}.json"
  local blog="$OUT/${name}.benchlock.log"
  if is_clean_json "$json" 2>/dev/null; then
    echo "=== SKIP $name (already clean) ==="
    return 0
  fi
  local deadline=$(( $(date +%s) + 21600 ))
  local attempt=0
  while [ "$(date +%s)" -lt "$deadline" ]; do
    # Become admissible BEFORE taking the host-wide benchlock, so a loud qb1 never makes this driver
    # sit inside the lock and starve the other benchlock waiters.
    if ! "$OUT/clean_ab_leg.sh" --check 2>/dev/null; then
      sleep 60
      continue
    fi
    attempt=$((attempt + 1))
    echo "=== ABBA LEG: $name ($attr) attempt=$attempt at $(date -Is) load=$(cat /proc/loadavg) ==="
    set +e
    BENCHLOCK_LOAD_WAIT_S=120 BENCHLOCK_WAIT_S=3600 BENCHLOCK_MAXLOAD=2.0 \
      /home/ttuser/.coworker/scripts/benchlock.sh "bzx-trunk-trace-$name" -- \
      "$OUT/clean_ab_leg.sh" \
      "$PY" "$WT/perf/of3_4xpd/xmodel_ab.py" \
        --model boltz2 --tree "$WT" --size 512 --trace --repeat 8 \
        --ab-attr "$attr" --label "$name" --out "$json" \
      2> >(tee "$blog" >&2)
    rc=$?
    set -e
    if [ "$rc" -eq 75 ]; then
      echo "=== $name attempt=$attempt deferred (rc=75, box busy), sleeping 30s at $(date -Is) ==="
      sleep 30
      continue
    fi
    if [ "$rc" -ne 0 ]; then
      echo "=== $name attempt=$attempt FAILED rc=$rc at $(date -Is) ==="
      sleep 60
      continue
    fi
    if is_clean_json "$json"; then
      echo "=== CLEAN PASS $name at $(date -Is) ==="
      return 0
    else
      echo "=== CONTAMINATED $name attempt=$attempt, archiving and retrying after 120s ==="
      mv "$json" "$OUT/${name}.contaminated.${attempt}.json"
      sleep 120
    fi
  done
  echo "=== TIMEOUT waiting for clean window on $name at $(date -Is) ==="
  return 1
}

run_leg "abba_both" "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg "abba_l5"   "tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg "abba_l1b"  "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"

echo "=== FINAL SUMMARY ==="
"$PY" - << "PY"
import json, statistics
from pathlib import Path
out = Path("/home/ttuser/.coworker/wt/bzx-trunk-trace/perf/bzx_trunk_trace")
for name in ("abba_both", "abba_l5", "abba_l1b"):
    p = out / f"{name}.json"
    if not p.exists():
        print(f"{name}: MISSING")
        continue
    d = json.loads(p.read_text())
    ab = d.get("ab_attr_s", {})
    on_s, off_s = ab.get("on", []), ab.get("off", [])
    deltas = [a - b for a, b in zip(on_s, off_s)]
    q = [(deltas[i] + deltas[i + 1]) / 2 for i in range(1, len(deltas) - 1, 2)]
    bal = statistics.fmean(q) if q else float("nan")
    bse = statistics.stdev(q) / len(q) ** 0.5 if len(q) > 1 else float("nan")
    clks = [f["aiclk"]["median"] for f in d["folds"] if f.get("aiclk", {}).get("median")]
    cmins = [f["aiclk"]["min"] for f in d["folds"] if f.get("aiclk", {}).get("min")]
    loads = [float(f["loadavg"][0]) for f in d["folds"]]
    cifs = {tuple(f["cif_sha256"].values()) for f in d["folds"]}
    print(f"{name}: on_med={statistics.median(on_s):.3f}s off_med={statistics.median(off_s):.3f}s "
          f"paired_delta_med={statistics.median(deltas):+.3f}s "
          f"balanced_delta={bal:+.3f}s se={bse:.3f}s deltas={[round(x,3) for x in deltas]} "
          f"clk_med_min={min(clks) if clks else None} clk_abs_min={min(cmins) if cmins else None} "
          f"clk_med={statistics.median(clks) if clks else None} "
          f"max_load={max(loads):.2f} unique_cifs={len(cifs)} cifs={cifs}")
PY
echo "=== ABBA DONE $(date -Is) ==="
