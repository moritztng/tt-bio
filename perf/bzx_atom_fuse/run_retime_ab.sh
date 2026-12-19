#!/usr/bin/env bash
# Merged-tree re-time of the S7 stack, pre-registered 2026-12-19T11:30Z before any rep.
#
# Why: the -0.178 +- 0.026 s/fold confirmatory number was measured at 6d95b0a09, 93 commits behind
# main. The branch has since merged origin/main at 6406551be, which brought dit_gres_96 and
# dit_fc12g_b2a_96 into the shipped Blackhole normal set. Those are token-DiT levers and the stack
# is atom-DiT + MSA OPM, so the overlap should be small, but the board number has to come from the
# tree that would ship.
#   stack     = opm_fused,atom_dit_fuse  (44-fold S7 grade PASS, 2026-12-19T11:25Z)
#   design    = ctrl_a (80), stack (160), ctrl_b (80), controls bracketing the lever leg in time.
#   grade     = summarize_ab.py unchanged, stack leg against the pooled c4 controls.
#   predicted = -0.17 s/fold (range -0.12..-0.22), written before the run.
set -uo pipefail
WT="/home/ttuser/.coworker/wt/bzx-atom-fuse"
PY="/home/ttuser/tt-bio-dev/env/bin/python3"
OUT="$WT/perf/bzx_atom_fuse/out"
SUM="$WT/perf/bzx_atom_fuse/summarize_ab.py"
BOOK="/home/ttuser/spd/feed/book.py"
CARD="${CARD:-0}"
mkdir -p "$OUT"
cd "$WT" || exit 1

export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=$CARD
export TT_BIO_LEASE_CARDS=$CARD
export TT_BIO_LEASE_HOLDER="worker:bzx-atom-fuse"

echo "=== START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) card=$CARD tree=$(git rev-parse --short HEAD) ==="

wait_for_card() { # block while a foreign booking holds this card
  local i=0
  while timeout 60 python3 "$BOOK" active "$CARD" --except fleet-bzx-atom-fuse >/dev/null 2>&1; do
    i=$((i + 1))
    [ "$i" -gt 120 ] && { echo "ERROR: card $CARD still foreign-booked after 2h" >&2; return 1; }
    echo "$(date -u +%H:%M:%SZ) card $CARD held by a foreign booking, waiting 60s"
    sleep 60
  done
  return 0
}

run_leg() {
  local label="$1" levers="$2" repeat="$3"
  local jf="$OUT/c4_${label}.json"
  local attempt=0 rc
  while [ "$attempt" -lt 6 ]; do
    attempt=$((attempt + 1))
    if [ -s "$jf" ] && ! "$PY" "$SUM" "$jf" | grep -q "NEED_MORE"; then
      echo "--- [$label] already has a graded run ---"; return 0
    fi
    wait_for_card || return 1
    echo "--- ABBA [$label] attempt=$attempt levers=$levers repeat=$repeat $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=420 \
      timeout 7200 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-atom-fuse-c4-$label" -- \
      "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
        --repeat "$repeat" --ab-lever "$levers" --label "$label" --out "$jf"
    rc=$?
    [ "$rc" -eq 0 ] && return 0
    echo "$(date -u +%H:%M:%SZ) [$label] xmodel_ab rc=$rc, retrying in 120s"
    sleep 120
  done
  echo "ERROR: [$label] no graded run after 6 attempts" >&2
  return 1
}

run_leg "ctrl_a" "none"                    80
run_leg "stack"  "opm_fused,atom_dit_fuse" 160
run_leg "ctrl_b" "none"                    80

"$PY" "$SUM" --floor "$OUT/c4_ctrl_a.json" --floor "$OUT/c4_ctrl_b.json" "$OUT/c4_stack.json" \
  | tee "$OUT/retime_ab_summary.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/RETIME_AB_DONE"
echo "=== DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
