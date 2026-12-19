#!/usr/bin/env bash
set -euo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT="$WT/perf/bzx_trunk_trace"
cd "$WT"
export TT_VISIBLE_DEVICES=1
export TT_BIO_LEASE_CARDS=1
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

echo "=== START $(date -Is) load=$(cat /proc/loadavg) ==="

echo "=== 1. MULTI-SIZE BIT-EXACTNESS & DRAM SMOKE ==="
"$PY" "$OUT/smoke_verify.py"

run_leg() {
  local name="$1"
  local attr="$2"
  local json="$OUT/${name}.json"
  local blog="$OUT/${name}.benchlock.log"
  echo "=== ABBA LEG: $name ($attr) at $(date -Is) ==="
  BENCHLOCK_LOAD_WAIT_S=5400 BENCHLOCK_WAIT_S=7200 BENCHLOCK_MAXLOAD=2.0 \
    /home/ttuser/.coworker/scripts/benchlock.sh "bzx-trunk-trace-$name" -- \
    "$PY" "$WT/perf/of3_4xpd/xmodel_ab.py" \
      --model boltz2 --tree "$WT" --size 512 --trace --repeat 6 \
      --ab-attr "$attr" --label "$name" --out "$json" \
    2> >(tee "$blog" >&2)
  echo "=== FINISHED LEG $name at $(date -Is) ==="
}

run_leg "abba_both" "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg "abba_l5"   "tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg "abba_l1b"  "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"

echo "=== SUMMARY ==="
"$PY" - << "PY"
import json, statistics
from pathlib import Path
out = Path("/home/ttuser/.coworker/wt/bzx-trunk-trace/perf/bzx_trunk_trace")
for name in ("abba_both", "abba_l5", "abba_l1b"):
    p = out / f"{name}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    ab = d.get("ab_attr_s", {})
    on_s = ab.get("on", [])
    off_s = ab.get("off", [])
    deltas = [a - b for a, b in zip(on_s, off_s)]
    clks = [f["aiclk"]["median"] for f in d["folds"] if f.get("aiclk", {}).get("median")]
    loads = [float(f["loadavg"][0]) for f in d["folds"]]
    cifs = {tuple(f["cif_sha256"].values()) for f in d["folds"]}
    print(f"{name}: on_med={statistics.median(on_s):.3f}s off_med={statistics.median(off_s):.3f}s "
          f"paired_delta_med={statistics.median(deltas):+.3f}s "
          f"deltas={[round(x,3) for x in deltas]} "
          f"clk_min={min(clks) if clks else None} clk_med={statistics.median(clks) if clks else None} "
          f"max_load={max(loads):.2f} unique_cifs={len(cifs)} cifs={cifs}")
PY
echo "=== DONE $(date -Is) ==="
