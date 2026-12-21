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
  say "RUN card-free check_modes + bmm_res checks"
  (cd "$T" && TT_VISIBLE_DEVICES="" PYTHONPATH="$T" python perf/rfd4/wh_pair_ws/check_modes.py > "$OUT/check_modes.json" && \
    TT_VISIBLE_DEVICES="" PYTHONPATH="$T" python -c '
import tests.test_bmm_res_cb_bytes as M
class MP:
    def __init__(self): self.saved = []
    def setattr(self, obj, name, val):
        self.saved.append((obj, name, getattr(obj, name))); setattr(obj, name, val)
    def undo(self):
        for o, n, v in reversed(self.saved): setattr(o, n, v)
for name in sorted(dir(M)):
    if name.startswith("test_"):
        fn = getattr(M, name)
        if fn.__code__.co_argcount == 1:
            mp = MP()
            try: fn(mp)
            finally: mp.undo()
        else:
            fn()
        print("PASS", name)
') > "$OUT/pytest.log" 2>&1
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
