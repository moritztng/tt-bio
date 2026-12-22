#!/bin/bash
# rfn-wh-t1-or-v2: Stage 2 micro-screen on .103/.108 lend pool.
#   0. Card-free check_modes.py + test_rfd4_wh_t1_or + test_rfd4_bh_t1_or
#   1. screen_wh_t1_or_v2.py at 352 b4 bfp8 (padded 336 mask), AICLK sampled per arm
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t1-or-v2
T=${TREE:?TREE unset}
OUT=$R/out/screen
mkdir -p "$OUT" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/screen.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

chip_tag > "$OUT/chip"
say "START chip=$CHIP tree=$T"

if [ ! -f "$OUT/checks.done" ]; then
  unset TT_BIO_LEVERS
  PYTHONPATH="$T" python3 "$T/perf/rfd4/wh_pair_ws/check_modes.py" > "$OUT/check_modes.json" || exit $?
  TT_VISIBLE_DEVICES="" PYTHONPATH="$T" python - <<'PY' > "$OUT/unit_tests.log" 2>&1 || exit $?
import inspect, sys, tempfile, types
from pathlib import Path
if "pytest" not in sys.modules:
    try:
        import pytest  # noqa: F401
    except ModuleNotFoundError:
        pm = types.ModuleType("pytest")
        pm.mark = types.SimpleNamespace(parametrize=lambda *a, **kw: (lambda f: f))
        sys.modules["pytest"] = pm
import tests.test_rfd4_wh_t1_or as m1
import tests.test_rfd4_bh_t1_or as m2

class DummyMP:
    def __init__(self):
        self._undo = []
    def setattr(self, obj, name, val):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)
    def undo(self):
        for obj, name, val in reversed(self._undo):
            setattr(obj, name, val)

n = 0
for mod in (m1, m2):
    for name, fn in vars(mod).items():
        if not (name.startswith("test_") and callable(fn)):
            continue
        sig = inspect.signature(fn)
        if "shape_tag" in sig.parameters:
            for st in ("512_b4", "256_b32", "128_b128"):
                fn(shape_tag=st)
                print(f"PASS {mod.__name__}::{name}[{st}]")
                n += 1
            continue
        mp = DummyMP()
        kw = {}
        if "monkeypatch" in sig.parameters:
            kw["monkeypatch"] = mp
        if "tmp_path" in sig.parameters:
            kw["tmp_path"] = Path(tempfile.mkdtemp())
        try:
            fn(**kw)
            print(f"PASS {mod.__name__}::{name}")
            n += 1
        finally:
            mp.undo()
print(f"ALL {n}/{n} PASSED")
PY
  touch "$OUT/checks.done"
  say "PASS card-free checks"
fi

if [ ! -f "$OUT/screen.done" ]; then
  unset TT_BIO_LEVERS
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$OUT/cell" 900 -- \
    env PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_t1_or_v2/screen_wh_t1_or_v2.py" \
      --n 352 --valid 336 --batch 4 --reps 12 --warmup 3 \
      --out "$OUT/screen.json" || {
    rc=$?
    say "FAIL screen rc=$rc"
    exit "$rc"
  }
  touch "$OUT/screen.done"
  say "PASS screen"
fi

touch "$OUT/ALL_DONE"
say "ALL_DONE"
