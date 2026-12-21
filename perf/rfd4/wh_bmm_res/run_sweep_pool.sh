#!/bin/bash
# rfn-wh-bmm-res: Stage 1 sweep + card-free checks on .108/.103 lend pool.
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-bmm-res
T=${TREE:?TREE unset}
OUT=$R/out/sweep_v1
mkdir -p "$OUT" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/sweep.log"; }

# 0. Card-free unit checks
if [ ! -f "$OUT/pytest.done" ]; then
  say "RUN card-free pytest + check_modes"
  (cd "$T" && TT_VISIBLE_DEVICES="" PYTHONPATH="$T" python3 -m pytest tests/test_bmm_res_cb_bytes.py && \
    TT_VISIBLE_DEVICES="" PYTHONPATH="$T" python3 perf/rfd4/wh_pair_ws/check_modes.py > "$OUT/check_modes.json") \
    > "$OUT/pytest.log" 2>&1
  rc=$?
  say "END pytest rc=$rc"
  [ "$rc" = 0 ] || exit "$rc"
  touch "$OUT/pytest.done"
fi

# 1. Interleaved WH 336 b4 sweep + bitcheck
if [ ! -f "$OUT/sweep.done" ]; then
  say "RUN sweep_wh.py chip=$CHIP"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$OUT/cell" 1800 -- \
    env PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_bmm_res/sweep_wh.py" \
      --out "$OUT/sweep_v1.jsonl" --best "$OUT/best_v1.json" --reps 12 --rounds 3
  rc=$?
  say "END sweep_wh.py rc=$rc"
  [ "$rc" = 0 ] || exit "$rc"
  touch "$OUT/sweep.done"
fi

touch "$OUT/ALL_DONE"
say "ALL_DONE"
