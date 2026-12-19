#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-kern
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-kern
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUTD="$WT/perf/bzx_trunk_kern/out/chain2"
mkdir -p "$OUTD/triatt_edge" "$OUTD/t1_b8b"
REPEAT=12

# chain1 started a leg at 1-min 1.95 while the 5-min average was 2.53 and climbing,
# and both legs then ran at ~4. Require both averages to be low, and keep the wait
# short: the caller holds benchlock here, so a long wait blocks every other row.
quiet_wait() {
  local deadline=$(( $(date +%s) + 600 ))
  while :; do
    read -r l1 l5 _ < /proc/loadavg
    if awk -v a="$l1" -v b="$l5" 'BEGIN{exit !(a+0 < 1.50 && b+0 < 2.50)}'; then
      echo "quiet_wait: ok loadavg=$l1 $l5 $(date -u +%FT%TZ)"
      return 0
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "quiet_wait: give up, loadavg=$l1 $l5 $(date -u +%FT%TZ)"
      return 1
    fi
    sleep 20
  done
}

# A finished leg is never re-run: the retry loop must not throw away a clean leg
# because the box went hot again before the second one.
leg_done() {
  "$PY" - "$1" "$REPEAT" <<'PYEOF'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
try:
    d = json.loads(p.read_text())
except Exception:
    sys.exit(1)
ab = d.get("ab_attr_s") or d.get("ab_lever_s") or {}
sys.exit(0 if len(ab.get("delta", [])) >= int(sys.argv[2]) else 1)
PYEOF
}

run_leg() {
  local label="$1" sub="$2" flag="$3" val="$4"
  if leg_done "$OUTD/$sub/ab.json"; then
    echo "=== $label already complete, skipping $(date -u +%FT%TZ) ==="
    return 0
  fi
  if ! quiet_wait; then
    echo "=== $label SKIPPED: box not quiet $(date -u +%FT%TZ) ==="
    return 76
  fi
  echo "=== $label start $(date -u +%FT%TZ) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  timeout 3600 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace "$flag" "$val" --repeat "$REPEAT" \
    --label "$label" --out "$OUTD/$sub/ab.json"
  local rc=$?
  echo "=== $label done rc=$rc $(date -u +%FT%TZ) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  return $rc
}

echo "=== chain2_inner start $(date -u +%FT%TZ) host=$(hostname) card=$TT_VISIBLE_DEVICES head=$(git rev-parse --short HEAD) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ==="
run_leg triatt_edge_n12 triatt_edge --ab-attr "tt_bio.triatt_sdpa_tail:PACK_ODD_EDGE=1/0"
rc1=$?
run_leg t1_b8b_n12 t1_b8b --ab-lever "trimul_t1_b8b"
rc2=$?

if [ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ]; then
  "$PY" "$WT/perf/bzx_trunk_kern/chain2_summary.py" "$OUTD" | tee "$OUTD/summary.txt"
  echo "=== chain2_inner done rc1=$rc1 rc2=$rc2 $(date -u +%FT%TZ) ==="
  exit 0
fi
echo "=== chain2_inner incomplete rc1=$rc1 rc2=$rc2 $(date -u +%FT%TZ) ==="
# 76 asks the caller to release the lock and come back; any other failure is real.
if { [ "$rc1" -eq 76 ] || [ "$rc1" -eq 0 ]; } && { [ "$rc2" -eq 76 ] || [ "$rc2" -eq 0 ]; }; then
  exit 76
fi
exit $(( rc1 ? rc1 : rc2 ))
