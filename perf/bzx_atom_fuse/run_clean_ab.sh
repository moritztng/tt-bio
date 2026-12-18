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

run_ab() {
  local label="$1"
  local levers="$2"
  echo "--- ABBA [$label] levers=$levers $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
  /home/ttuser/.coworker/scripts/benchlock.sh "bzx-atom-fuse-$label" -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py \
      --model boltz2 --tree "$WT" --size 512 --trace --repeat 6 \
      --ab-lever "$levers" --label "$label" \
      --out "$OUT/ab_${label}.json"
}

# 1. Full stack + individual levers under benchlock (load < 2, AICLK sampled during folds)
run_ab "stack_all" "opm_fused,atom_dit_fuse,dit_sparse_a2t"
run_ab "opm_fused" "opm_fused"
run_ab "atom_dit_fuse" "atom_dit_fuse"
run_ab "dit_sparse_a2t" "dit_sparse_a2t"
run_ab "atom_sdpa_frame" "atom_sdpa_frame"

# 2. Odd-k_span 3-complex check + multi-size smokes (outside benchlock)
echo "--- SMOKES + 9LV4/9TY2/9W3L $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
"$PY" perf/bzx_atom_fuse/smoke_and_sparse3.py

echo "=== DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
