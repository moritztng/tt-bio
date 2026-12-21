#!/bin/bash
# rfn-wh-bmm-res-promote: single resumable prio-1 .103/.108 verification job.
# Verifies trimul_bres_wh_dram in WH_NORMAL_LEVERS / WH_FAST_LEVERS (62 WH / 56 BH):
#   0. Card-free check_modes.py + test_bmm_res_cb_bytes.py
#   1. Multi-shape WH smokes (TT_BIO_LEVERS unset): 128 b8, 256 b4, 512 b1, 352 b4 normal, 352 b4 --fast
#   2. 336 b4 default digest check (matches WH-BMM-RES.md c9b83ba6ed1df859) + 336 b1 quick check
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-bmm-res-promote
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/verify
mkdir -p "$OUT" "$R/specs" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

# Derive 128/256/352/512 specs from rfd4_S336.yaml (target chain A = 115 tokens).
S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
for t in 128 256 352 512; do
  b=$((t - 115))
  sed -e "s|\"221-221, |\"$b-$b, |" \
      -e "s|input: \.\./\.\./|input: $T/perf/|" \
      "$S336" > "$R/specs/rfd4_S$t.yaml"
done

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/verify.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

run_one() {  # tag spec batch batches seed mode(normal|fast) timeout_s
  local tag=$1 spec=$2 batch=$3 batches=$4 seed=$5 mode=$6 tmo=$7
  local d="$OUT/$tag"
  [ -f "$d/done" ] && { say "SKIP $tag (done)"; return 0; }
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  unset TT_BIO_LEVERS
  say "RUN $tag chip=$CHIP mode=$mode batch=$batch batches=$batches seed=$seed"
  local pycmd=(python)
  if [ "$mode" = "fast" ]; then
    pycmd=(python -c 'import os, runpy, sys; from tt_bio.tenstorrent import set_fast_mode; set_fast_mode(True); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name="__main__")')
  fi
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    "${pycmd[@]}" "$T/perf/rfd4/wh_bmm_res/run_fair_with_cfg.py" \
      --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch "$batch" --batches "$batches" \
      --max-attempts "$batches" --seed "$seed" --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

# 0. Card-free mode check + bmm_res unit checks (no pytest required in japanfold venv)
if [ ! -f "$OUT/check_modes.done" ]; then
  unset TT_BIO_LEVERS
  PYTHONPATH="$T" python3 "$T/perf/rfd4/wh_pair_ws/check_modes.py" > "$OUT/check_modes.json" || exit $?
  touch "$OUT/check_modes.done"
  say "PASS check_modes"
fi

if [ ! -f "$OUT/bmm_res_tests.done" ]; then
  unset TT_BIO_LEVERS
  TT_VISIBLE_DEVICES="" PYTHONPATH="$T" python3 - <<'PY' > "$OUT/bmm_res_tests.log" 2>&1 || exit $?
import inspect, tempfile
from pathlib import Path
from types import SimpleNamespace
import tests.test_bmm_res_cb_bytes as mod

class DummyMP:
    def __init__(self):
        self._undo = []
    def setattr(self, obj, name, val):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)
    def undo(self):
        for obj, name, val in reversed(self._undo):
            setattr(obj, name, val)

fns = [(k, v) for k, v in vars(mod).items() if k.startswith("test_") and callable(v)]
for name, fn in fns:
    sig = inspect.signature(fn)
    mp = DummyMP()
    kw = {}
    if "monkeypatch" in sig.parameters:
        kw["monkeypatch"] = mp
    if "tmp_path" in sig.parameters:
        kw["tmp_path"] = Path(tempfile.mkdtemp())
    try:
        fn(**kw)
        print(f"PASS {name}")
    finally:
        mp.undo()
print(f"ALL {len(fns)}/{len(fns)} PASSED")
PY
  touch "$OUT/bmm_res_tests.done"
  say "PASS bmm_res_tests"
fi

# 1. Multi-shape WH smokes (defaults unset)
run_one smoke_128_b8_normal   "$R/specs/rfd4_S128.yaml" 8 1 1000 normal 600 || exit $?
run_one smoke_256_b4_normal   "$R/specs/rfd4_S256.yaml" 4 1 1000 normal 600 || exit $?
run_one smoke_512_b1_normal   "$R/specs/rfd4_S512.yaml" 1 1 1000 normal 600 || exit $?
run_one smoke_352_b4_normal   "$R/specs/rfd4_S352.yaml" 4 1 1000 normal 600 || exit $?
run_one smoke_352_b4_fast     "$R/specs/rfd4_S352.yaml" 4 1 1000 fast   600 || exit $?

# 2. 336 b4 default digest check + 336 b1 quick check
run_one default_336_b4_normal "$S336" 4 1 1000 normal 600 || exit $?
run_one default_336_b1_normal "$S336" 1 1 1000 normal 600 || exit $?

touch "$OUT/ALL_DONE"
say "ALL_DONE"
