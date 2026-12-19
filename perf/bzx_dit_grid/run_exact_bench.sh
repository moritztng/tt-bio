#!/bin/bash
# Single-benchlock clean ABBA (both + fc12g-incremental) + Tracy profile on the 100% bit-exact build.
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-grid
cd "$WT" || exit 1
OUTD="$WT/perf/bzx_dit_grid/out"
mkdir -p "$OUTD"
PYW=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-grid

echo "=== EXACT BENCH START $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) card=2 ==="

run_inside_lock() {
  local l1
  l1=$(cut -d" " -f1 /proc/loadavg)
  echo "lock-acquired $(date -u +%FT%TZ) loadavg=$(cat /proc/loadavg)"
  if ! awk -v a="$l1" 'BEGIN{exit !(a+0 < 2.0)}'; then
    echo "REFUSE: load1=$l1 >= 2.0 after benchlock wait; releasing to retry"
    return 2
  fi

  echo "--- 1/3: ABBA dit_gres_96,dit_fc12g_b2a_96 (repeat=9, pairs 1..8 warm) ---"
  timeout 600 env PYTHONPATH="$WT" "$PYW" perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$WT" --size 512 --trace --repeat 9 \
    --ab-lever dit_gres_96,dit_fc12g_b2a_96 \
    --label bzx-dit-grid-both-exact \
    --out "$OUTD/ab_both_exact.json"
  local rc1=$?
  echo "ab_both rc=$rc1 $(date -u +%FT%TZ) loadavg=$(cat /proc/loadavg)"
  [ $rc1 -eq 0 ] || return $rc1

  echo "--- 2/3: ABBA dit_fc12g_b2a_96 incremental over dit_gres_96 (repeat=7, pairs 1..6 warm) ---"
  timeout 600 env PYTHONPATH="$WT" "$PYW" perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$WT" --size 512 --trace --repeat 7 \
    --ab-lever dit_fc12g_b2a_96 \
    --label bzx-dit-grid-fc12g-exact \
    --out "$OUTD/ab_fc12g_exact.json"
  local rc2=$?
  echo "ab_fc12g rc=$rc2 $(date -u +%FT%TZ) loadavg=$(cat /proc/loadavg)"
  [ $rc2 -eq 0 ] || return $rc2

  echo "--- 3/3: Tracy profile_step on bit-exact build ---"
  ( export TT_METAL_HOME=/home/ttuser/tt-metal-b2z
    export PYTHONPATH="$WT:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME"
    unset LD_LIBRARY_PATH
    export PATH="/home/ttuser/tt-bio-dev/env/bin:$PATH"
    rm -rf "$OUTD/prof_exact"
    timeout 600 "$PYW" -m tracy -r --no-op-info-cache --op-support-count 60000 -o "$OUTD/prof_exact" -- \
      perf/bzx_d3/step_census.py --mode profile --reps 3 --warm-steps 4 --recycles 0 --out "$OUTD/prof_exact.json" )
  local rc3=$?
  echo "tracy rc=$rc3 $(date -u +%FT%TZ)"
  if [ $rc3 -eq 0 ]; then
    env PYTHONPATH="$WT" "$PYW" perf/bzx_d3/step_report.py "$OUTD/prof_exact" --reps 3 --out "$OUTD/split_exact.json" \
      > "$OUTD/split_exact.txt" 2>&1
    echo "report rc=$? $(date -u +%FT%TZ)"
    head -n 35 "$OUTD/split_exact.txt"
  fi
  return $rc3
}

export -f run_inside_lock
export WT OUTD PYW

for attempt in 1 2 3 4; do
  echo "attempt=$attempt $(date -u +%FT%TZ)"
  BENCHLOCK_WAIT_S=5400 BENCHLOCK_LOAD_WAIT_S=900 BENCHLOCK_MAXLOAD=1.95 \
    /home/ttuser/.coworker/scripts/benchlock.sh bzx-dit-grid -- bash -c "run_inside_lock"
  rc=$?
  echo "attempt=$attempt finished rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && break
  sleep 120
done
echo "=== EXACT BENCH DONE $(date -u +%FT%TZ) ==="
