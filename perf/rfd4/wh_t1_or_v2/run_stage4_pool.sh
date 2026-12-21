#!/bin/bash
# rfn-wh-t1-or-v2 Stage 4: single resumable prio-1 .103 job for opt-in WH `trimul_t1_or` v2.
# Tests the auto-selected WH v2 profile (T1_OR_WH_V2=True, NO --cfg-json override):
#   0. Card-free check_modes.py + unit tests (test_rfd4_wh_t1_or + test_rfd4_bh_t1_or)
#   1. Multi-shape smokes (+trimul_t1_or): 128 b8, 256 b4, 512 b1, 336 b1, 352 b4 normal, 352 b4 --fast
#   2. Official n=32 binder grade chunks at 336 b4 (4 chunks x 8 warm designs = 32 designs/arm)
#      Pairs: (base_a0, cand_a0) seed 1000 -> warm 1010/1011 (matches Stage 3 ABBA digests)
#             (cand_a1, base_a1) seed 1002 -> warm 1012/1013
#             (base_b0, cand_b0) seed 1100 -> warm 1110/1111
#             (cand_b1, base_b1) seed 1102 -> warm 1112/1113
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t1-or-v2
T=${TREE:?TREE unset}
CACHE=${CACHE:-/home/ubuntu/japanfold/cache}
OUT=$R/out/stage4
mkdir -p "$OUT" "$R/specs" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
for t in 128 256 352 512; do
  b=$((t - 115))
  sed -e "s|\"221-221, |\"$b-$b, |" \
      -e "s|input: \.\./\.\./|input: $T/perf/|" \
      "$S336" > "$R/specs/rfd4_S$t.yaml"
done

export TT_BIO_CACHE="${TT_BIO_CACHE:-$CACHE/weights}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-$CACHE/weights}"
export HF_HOME="${HF_HOME:-$CACHE/huggingface}"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/stage4.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

clear_env() {
  unset TT_BIO_LEVERS
}

set_arm_env() {
  clear_env
  case "$1" in
    base) ;;
    cand) export TT_BIO_LEVERS="+trimul_t1_or" ;;
    *) echo "unknown arm: $1" >&2; return 2 ;;
  esac
}

run_one() {  # tag spec batch batches seed arm mode(normal|fast) timeout_s
  local tag=$1 spec=$2 batch=$3 batches=$4 seed=$5 arm=$6 mode=$7 tmo=$8
  local d="$OUT/$tag"
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  set_arm_env "$arm" || return $?
  local fflag=""
  [ "$mode" = "fast" ] && fflag="--fast"
  say "RUN $tag chip=$CHIP arm=$arm mode=$mode batch=$batch batches=$batches seed=$seed lev=${TT_BIO_LEVERS:-UNSET}"
  if [ "$arm" = "cand" ]; then
    TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
      env TT_BIO_LEVERS="+trimul_t1_or" PYTHONPATH="$T:$T/perf" \
      python "$T/perf/rfd4/wh_t1_or_v2/fair_counted.py" $fflag \
        --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
        --max-foreign-cores 60 --quiet-timeout 0 \
        --batch "$batch" --batches "$batches" --max-attempts "$batches" \
        --seed "$seed" --out "$d/fair"
  else
    TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
      env -u TT_BIO_LEVERS PYTHONPATH="$T:$T/perf" \
      python "$T/perf/rfd4/wh_t1_or_v2/fair_counted.py" $fflag \
        --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
        --max-foreign-cores 60 --quiet-timeout 0 \
        --batch "$batch" --batches "$batches" --max-attempts "$batches" \
        --seed "$seed" --out "$d/fair"
  fi
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

smoke_one() {  # tag spec batch batches seed mode tmo
  local tag=$1
  [ -f "$OUT/$tag/done" ] && { say "SKIP $tag (done)"; return 0; }
  run_one "$tag" "$2" "$3" "$4" "$5" cand "$6" "$7"
}

grade_chunk() {  # tag arm seed
  local tag=$1 arm=$2 seed=$3
  [ -f "$OUT/$tag/done" ] && { say "SKIP $tag (done)"; return 0; }
  run_one "$tag" "$S336" 4 2 "$seed" "$arm" normal 900
}

# 0. Card-free checks
if [ ! -f "$OUT/checks.done" ]; then
  clear_env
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

# 1. Multi-shape smokes (+trimul_t1_or, auto WH v2 profile)
smoke_one smoke_128_b8_normal "$R/specs/rfd4_S128.yaml" 8 1 1000 normal 600 || exit $?
smoke_one smoke_256_b4_normal "$R/specs/rfd4_S256.yaml" 4 1 1000 normal 600 || exit $?
smoke_one smoke_512_b1_normal "$R/specs/rfd4_S512.yaml" 1 1 1000 normal 600 || exit $?
smoke_one smoke_336_b1_normal "$S336"                  1 1 1000 normal 600 || exit $?
smoke_one smoke_352_b4_normal "$R/specs/rfd4_S352.yaml" 4 1 1000 normal 600 || exit $?
smoke_one smoke_352_b4_fast   "$R/specs/rfd4_S352.yaml" 4 1 1000 fast   600 || exit $?

# 2. Official n=32 binder grade chunks at 336 b4 (4 x 8 = 32 warm designs per arm)
grade_chunk grade_base_a0 base 1000 || exit $?
grade_chunk grade_cand_a0 cand 1000 || exit $?
grade_chunk grade_cand_a1 cand 1002 || exit $?
grade_chunk grade_base_a1 base 1002 || exit $?
grade_chunk grade_base_b0 base 1100 || exit $?
grade_chunk grade_cand_b0 cand 1100 || exit $?
grade_chunk grade_cand_b1 cand 1102 || exit $?
grade_chunk grade_base_b1 base 1102 || exit $?

touch "$OUT/ALL_DONE"
say "ALL_DONE"
