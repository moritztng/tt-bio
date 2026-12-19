#!/usr/bin/env bash
# Traced ABBA legs for bzx-atom-fuse on qb1 card 3, graded against an A/A floor measured in the
# same window (see perf/bzx_atom_fuse/summarize_ab.py for why a loadavg gate cannot pass here).
#
# Order: the A/A floor leg first -- it is the reference every other leg is graded against, and it
# has to see the same co-tenants. Each leg takes benchlock for its own run, so other rows can
# interleave between legs instead of queueing behind one multi-hour hold.
set -uo pipefail
WT="/home/ttuser/.coworker/wt/bzx-atom-fuse"
PY="/home/ttuser/tt-bio-dev/env/bin/python3"
OUT="$WT/perf/bzx_atom_fuse/out"
SUM="$WT/perf/bzx_atom_fuse/summarize_ab.py"
FLOOR="$OUT/ab_aa_floor.json"
REPEAT="${REPEAT:-10}"
mkdir -p "$OUT"
cd "$WT" || exit 1

export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=3
export TT_BIO_LEASE_CARDS=3
export TT_BIO_LEASE_HOLDER="worker:bzx-atom-fuse"

echo "=== START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) card=$TT_VISIBLE_DEVICES repeat=$REPEAT ==="

run_leg() {
  # Separate statements on purpose: bash expands every word of one `local` BEFORE assigning
  # any of them, so `jf="$OUT/ab_${label}.json"` on the same line reads an unset label.
  local label="$1"
  local levers="$2"
  local jf="$OUT/ab_${label}.json"
  local attempt=0
  local rc
  while [ "$attempt" -lt 3 ]; do
    attempt=$((attempt + 1))
    if [ -s "$jf" ] && ! "$PY" "$SUM" "$jf" | grep -q "NEED_MORE"; then
      echo "--- [$label] already has a graded run ---"
      return 0
    fi
    echo "--- ABBA [$label] attempt=$attempt levers=$levers $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=420 \
      timeout 3000 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-atom-fuse-$label" -- \
      "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
        --repeat "$REPEAT" --ab-lever "$levers" --label "$label" --out "$jf"
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "$(date -u +%H:%M:%SZ) [$label] xmodel_ab rc=$rc, retrying in 60s"
      sleep 60
      continue
    fi
    "$PY" "$SUM" --floor "$FLOOR" "$jf"
    if "$PY" "$SUM" --floor "$FLOOR" "$jf" | grep -q "NEED_MORE"; then
      echo "$(date -u +%H:%M:%SZ) [$label] too few clocked pairs, archiving and retrying"
      mv "$jf" "$OUT/ab_${label}.lowclk.$(date -u +%H%M%S).json"
      sleep 30
      continue
    fi
    return 0
  done
  echo "ERROR: [$label] no graded run after 3 attempts" >&2
  return 1
}

run_leg "aa_floor"        "none"
run_leg "stack_all"       "opm_fused,atom_dit_fuse,dit_sparse_a2t"
run_leg "opm_fused"       "opm_fused"
run_leg "atom_dit_fuse"   "atom_dit_fuse"
run_leg "dit_sparse_a2t"  "dit_sparse_a2t"
run_leg "atom_sdpa_frame" "atom_sdpa_frame"

"$PY" "$SUM" --floor "$FLOOR" \
  "$OUT/ab_stack_all.json" "$OUT/ab_opm_fused.json" "$OUT/ab_atom_dit_fuse.json" \
  "$OUT/ab_dit_sparse_a2t.json" "$OUT/ab_atom_sdpa_frame.json" \
  | tee "$OUT/clean_ab_summary.txt"

date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/CLEAN_AB_DONE"
echo "=== DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
