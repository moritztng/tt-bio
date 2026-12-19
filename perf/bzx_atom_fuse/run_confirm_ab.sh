#!/usr/bin/env bash
# Confirmatory round for the bzx-atom-fuse stack, pre-registered 2026-12-19T06:20Z before any run.
#
# Round two (run_clean_ab.sh, card 2, 29 quads a leg) left the stack at balanced -0.117 +- 0.044 s
# with 25/29 quads negative (sign test p = 1e-4): 2.7 SE, short of the 3 SE bar because three
# adjacent quads (7-9) caught a load event. Individual legs were never going to resolve at that n.
#
# This round answers one question: does the stack that goes to STACKS.md save time per fold?
#   stack  = opm_fused,atom_dit_fuse  (atom_sdpa_frame closed alone below the 0.03 s bar; dropped)
#   design = ctrl_a (REPEAT 100), stack (REPEAT 200), ctrl_b (REPEAT 100), controls bracketing
#            the lever leg in time so drift lands on both sides.
#   grade  = summarize_ab.py unchanged, the stack leg ALONE against the pooled c3 controls.
#   predicted = -0.10 s/fold (range -0.06..-0.15), written before the run.
set -uo pipefail
WT="/home/ttuser/.coworker/wt/bzx-atom-fuse"
PY="/home/ttuser/tt-bio-dev/env/bin/python3"
OUT="$WT/perf/bzx_atom_fuse/out"
SUM="$WT/perf/bzx_atom_fuse/summarize_ab.py"
mkdir -p "$OUT"
cd "$WT" || exit 1

export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=2
export TT_BIO_LEASE_CARDS=2
export TT_BIO_LEASE_HOLDER="worker:bzx-atom-fuse"

echo "=== START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) card=$TT_VISIBLE_DEVICES ==="

run_leg() {
  local label="$1"
  local levers="$2"
  local repeat="$3"
  local jf="$OUT/c3_${label}.json"
  local attempt=0
  local rc
  while [ "$attempt" -lt 6 ]; do
    attempt=$((attempt + 1))
    if [ -s "$jf" ] && ! "$PY" "$SUM" "$jf" | grep -q "NEED_MORE"; then
      echo "--- [$label] already has a graded run ---"
      return 0
    fi
    echo "--- ABBA [$label] attempt=$attempt levers=$levers repeat=$repeat $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=420 \
      timeout 7200 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-atom-fuse-c3-$label" -- \
      "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
        --repeat "$repeat" --ab-lever "$levers" --label "$label" --out "$jf"
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "$(date -u +%H:%M:%SZ) [$label] xmodel_ab rc=$rc, retrying in 120s"
      sleep 120
      continue
    fi
    return 0
  done
  echo "ERROR: [$label] no graded run after 6 attempts" >&2
  return 1
}

run_leg "ctrl_a" "none"                    100
run_leg "stack"  "opm_fused,atom_dit_fuse" 200
run_leg "ctrl_b" "none"                    100

"$PY" "$SUM" --floor "$OUT/c3_ctrl_a.json" --floor "$OUT/c3_ctrl_b.json" "$OUT/c3_stack.json" \
  | tee "$OUT/confirm_ab_summary.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/CONFIRM_AB_DONE"
echo "=== DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
