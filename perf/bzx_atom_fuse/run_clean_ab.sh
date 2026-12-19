#!/usr/bin/env bash
# Traced ABBA legs for bzx-atom-fuse on qb1 card 2 (UMD chip 2, 0000:42:00.0 = /dev/tenstorrent/3).
#
# Card 2, not card 3: chip_recover flagged qb1 chip 3 dirty at 2026-12-19T01:37Z (PCIe DPC CmpltTO
# on 0000:c1:00.0). The first round of legs ran on it and is archived under out/card3_dirty/.
#
# REPEAT=60 is the whole point of this version. The estimator is the balanced quad (adjacent pairs,
# opposite toggle order, so the ~0.069 s post-toggle host rebuild cancels) and its SE falls as
# 1/sqrt(quads). At REPEAT=10 a leg has 4 quads and an SE near 0.06-0.09 s, which cannot resolve a
# 0.1-0.3 s lever on a box with three co-tenant fold campaigns. At REPEAT=60 it has 29.
#
# Two A/A control legs, one first and one last, pool into the null the levers are graded against:
# the control is a measurement with its own SE, not a constant (see summarize_ab.py).
set -uo pipefail
WT="/home/ttuser/.coworker/wt/bzx-atom-fuse"
PY="/home/ttuser/tt-bio-dev/env/bin/python3"
OUT="$WT/perf/bzx_atom_fuse/out"
SUM="$WT/perf/bzx_atom_fuse/summarize_ab.py"
REPEAT="${REPEAT:-60}"
mkdir -p "$OUT"
cd "$WT" || exit 1

export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=2
export TT_BIO_LEASE_CARDS=2
export TT_BIO_LEASE_HOLDER="worker:bzx-atom-fuse"

echo "=== START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) card=$TT_VISIBLE_DEVICES repeat=$REPEAT ==="

run_leg() {
  # Separate statements on purpose: bash expands every word of one `local` BEFORE assigning
  # any of them, so `jf="$OUT/ab_${label}.json"` on the same line reads an unset label.
  local label="$1"
  local levers="$2"
  local jf="$OUT/c2_${label}.json"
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
      timeout 5400 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-atom-fuse-$label" -- \
      "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
        --repeat "$REPEAT" --ab-lever "$levers" --label "$label" --out "$jf"
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "$(date -u +%H:%M:%SZ) [$label] xmodel_ab rc=$rc, retrying in 60s"
      sleep 60
      continue
    fi
    "$PY" "$SUM" "$jf"
    return 0
  done
  echo "ERROR: [$label] no graded run after 3 attempts" >&2
  return 1
}

# dit_sparse_a2t is NOT a leg here and is not in the stack: it is already out of the Blackhole
# normal set as a wrong transform (5fbd94611), and this branch reproduces the damage -- 9W3L_512
# moves 8.51 A on its own and 7.69 A inside the stack, against a 0.60 A bar (out/smoke.log).
run_leg "aa_ctrl1"        "none"
run_leg "stack"           "opm_fused,atom_dit_fuse,atom_sdpa_frame"
run_leg "opm_fused"       "opm_fused"
run_leg "atom_dit_fuse"   "atom_dit_fuse"
run_leg "atom_sdpa_frame" "atom_sdpa_frame"
run_leg "aa_ctrl2"        "none"

"$PY" "$SUM" --floor "$OUT/c2_aa_ctrl1.json" --floor "$OUT/c2_aa_ctrl2.json" \
  "$OUT/c2_stack.json" "$OUT/c2_opm_fused.json" "$OUT/c2_atom_dit_fuse.json" \
  "$OUT/c2_atom_sdpa_frame.json" | tee "$OUT/clean_ab_summary.txt"

date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/CLEAN_AB_DONE"
echo "=== DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
