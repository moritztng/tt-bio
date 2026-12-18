#!/usr/bin/env bash
set -euo pipefail
WT="/home/ttuser/.coworker/wt/bzx-atom-fuse"
PY="/home/ttuser/tt-bio-dev/env/bin/python3"
OUT="$WT/perf/bzx_atom_fuse/out"
mkdir -p "$OUT"
cd "$WT"

export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=3
export TT_BIO_LEASE_CARDS=3
export TT_BIO_LEASE_HOLDER="worker:bzx-atom-fuse"

echo "=== START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) card=$TT_VISIBLE_DEVICES ==="

# Wait for smoke_and_sparse3.py if still running on card 3
while pgrep -f "smoke_and_sparse3.py" >/dev/null 2>&1; do
  echo "$(date -u +%H:%M:%SZ) waiting for smoke_and_sparse3.py to finish..."
  sleep 20
done

# Helper: returns 0 if 1-min loadavg < 1.80 (benchlock.sh checks active foreign_folds inside its 300s burst)
box_quiet() {
  local l
  l=$(cut -d" " -f1 /proc/loadavg)
  awk -v a="$l" "BEGIN{exit !(a+0 < 1.80)}"
}

leg_admitted() {
  local jf="$1"
  [ -s "$jf" ] || return 1
  "$PY" "$WT/perf/bzx_atom_fuse/summarize_ab.py" "$jf" | grep -q "ADMITTED"
}

run_ab() {
  local label="$1"
  local levers="$2"
  local jf="$OUT/ab_${label}.json"

  if leg_admitted "$jf"; then
    echo "--- SKIP [$label] already ADMITTED ---"
    return 0
  fi

  local attempt=0
  while [ "$attempt" -lt 4 ]; do
    attempt=$((attempt + 1))
    # Wait OUTSIDE benchlock until the box is actually quiet (never hog benchlock for hours)
    while ! box_quiet; do
      echo "$(date -u +%H:%M:%SZ) [$label] box busy (load=$(cut -d" " -f1 /proc/loadavg)), waiting outside benchlock..."
      sleep 30
    done

    echo "--- ABBA [$label] attempt=$attempt levers=$levers $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
    set +e
    BENCHLOCK_MAXLOAD=1.80 BENCHLOCK_LOAD_WAIT_S=300 \
      /home/ttuser/.coworker/scripts/benchlock.sh "bzx-atom-fuse-$label" -- \
      bash -c "
        l=\$(cut -d\" \" -f1 /proc/loadavg)
        if ! awk -v a=\"\$l\" \"BEGIN{exit !(a+0 < 2.0)}\"; then
          echo \"ABORT: load=\$l >= 2.0 inside lock\" >&2
          exit 76
        fi
        exec \"$PY\" perf/of3_4xpd/xmodel_ab.py \
          --model boltz2 --tree \"$WT\" --size 512 --trace --repeat 8 \
          --ab-lever \"$levers\" --label \"$label\" --out \"$jf\"
      "
    rc=$?
    set -e
    if [ "$rc" -eq 76 ]; then
      echo "$(date -u +%H:%M:%SZ) [$label] bounced on load inside lock, retrying after 60s..."
      sleep 60
      continue
    fi
    if [ "$rc" -ne 0 ]; then
      echo "$(date -u +%H:%M:%SZ) [$label] xmodel_ab rc=$rc, retrying after 60s..."
      sleep 60
      continue
    fi
    if leg_admitted "$jf"; then
      echo "$(date -u +%H:%M:%SZ) [$label] ADMITTED!"
      "$PY" "$WT/perf/bzx_atom_fuse/summarize_ab.py" "$jf"
      return 0
    else
      echo "$(date -u +%H:%M:%SZ) [$label] REJECTED (<6 clean warm pairs), archiving and retrying..."
      "$PY" "$WT/perf/bzx_atom_fuse/summarize_ab.py" "$jf" || true
      mv "$jf" "$OUT/ab_${label}.rejected.$(date -u +%H%M%S).json"
      sleep 60
    fi
  done
  echo "ERROR: [$label] failed to get ADMITTED clean ABBA after 4 attempts" >&2
  return 1
}

run_ab "stack_all" "opm_fused,atom_dit_fuse,dit_sparse_a2t"
run_ab "opm_fused" "opm_fused"
run_ab "atom_dit_fuse" "atom_dit_fuse"
run_ab "dit_sparse_a2t" "dit_sparse_a2t"
run_ab "atom_sdpa_frame" "atom_sdpa_frame"

"$PY" "$WT/perf/bzx_atom_fuse/summarize_ab.py" \
  "$OUT/ab_stack_all.json" "$OUT/ab_opm_fused.json" "$OUT/ab_atom_dit_fuse.json" \
  "$OUT/ab_dit_sparse_a2t.json" "$OUT/ab_atom_sdpa_frame.json" \
  | tee "$OUT/clean_ab_summary.txt"

date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/CLEAN_AB_DONE"
echo "=== DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
