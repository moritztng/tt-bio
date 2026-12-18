#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-kern
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-kern
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUTD="$WT/perf/bzx_trunk_kern/out/chain2"
mkdir -p "$OUTD/triatt_edge" "$OUTD/t1_b8b"

# Wait for a genuinely quiet box: chain1 started at 1-min 1.95 while the 5-min
# average was 2.53 and climbed back to 4.0 mid-leg, which contaminated both legs.
quiet_wait() {
  local deadline=$(( $(date +%s) + 10800 ))
  while :; do
    read -r l1 l5 _ < /proc/loadavg
    if awk -v a="$l1" -v b="$l5" 'BEGIN{exit !(a+0 < 1.50 && b+0 < 2.50)}'; then
      echo "quiet_wait: ok loadavg=$l1 $l5 $(date -u +%FT%TZ)"
      return 0
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "quiet_wait: TIMEOUT still loadavg=$l1 $l5 $(date -u +%FT%TZ)"
      return 1
    fi
    sleep 30
  done
}

run_leg() {
  local label="$1" sub="$2" flag="$3" val="$4"
  if ! quiet_wait; then
    echo "=== $label SKIPPED: box never went quiet $(date -u +%FT%TZ) ==="
    return 76
  fi
  echo "=== $label start $(date -u +%FT%TZ) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  timeout 3600 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace "$flag" "$val" --repeat 12 \
    --label "$label" --out "$OUTD/$sub/ab.json"
  local rc=$?
  echo "=== $label done rc=$rc $(date -u +%FT%TZ) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  return $rc
}

echo "=== chain2_inner start $(date -u +%FT%TZ) host=$(hostname) card=$TT_VISIBLE_DEVICES head=$(git rev-parse --short HEAD) ==="
run_leg triatt_edge_n12 triatt_edge --ab-attr "tt_bio.triatt_sdpa_tail:PACK_ODD_EDGE=1/0"
rc1=$?
run_leg t1_b8b_n12 t1_b8b --ab-lever "trimul_t1_b8b"
rc2=$?

"$PY" "$WT/perf/bzx_trunk_kern/chain2_summary.py" "$OUTD" | tee "$OUTD/summary.txt"
echo "=== chain2_inner done rc1=$rc1 rc2=$rc2 $(date -u +%FT%TZ) ==="
exit $(( rc1 || rc2 ))
