#!/usr/bin/env bash
# run15: the release-gate leg for this branch, on a compliant interpreter.
# qb2 has exactly one ttnn interpreter (/home/ttuser/tt-bio-dev/env) and it fails scripts/release_gate.py preflight
# three ways (assertpy missing, rdkit 2026.3.5 < declared 2026.9.1, pyarrow 25.0.1 >= declared 22). Upgrading the
# shared env would change fold results for every row on the box, so this builds a PRIVATE copy of it, brings the
# three declared pins up inside the copy, and runs the gate there. Nothing outside ~/bzx-gate is touched.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
SRC=/home/ttuser/tt-bio-dev/env
GENV=/home/ttuser/bzx-gate/env
CARD=${CARD:-3}
cd "$WT"
log(){ echo "$(date -u +%FT%TZ) $*"; }

if [ ! -x "$GENV/bin/python" ]; then
  log "copying $SRC -> $GENV"
  mkdir -p /home/ttuser/bzx-gate
  rm -rf "$GENV.part"
  cp -a "$SRC" "$GENV.part"; rc=$?
  [ $rc -eq 0 ] || { log "copy failed rc=$rc"; exit 1; }
  mv "$GENV.part" "$GENV"
fi
PY=$GENV/bin/python
log "gate interpreter $($PY -V 2>&1), prefix $($PY -c "import sys;print(sys.prefix)")"

"$PY" -m pip install --no-input --only-binary=:all: assertpy "rdkit>=2026.9.1" "pyarrow<22" > "$P/gate_venv_pip.log" 2>&1
rc=$?
log "pip rc=$rc (tail: $(tail -1 "$P/gate_venv_pip.log"))"

PYTHONPATH="$WT:$WT/scripts" "$PY" -c "
import pathlib, sys, gate_guard
p = gate_guard.declared_dependency_problems(pathlib.Path(\"$WT/pyproject.toml\"))
print(\"DEP PROBLEMS:\", p or \"none\")
sys.exit(1 if p else 0)"
rc=$?
log "dep preflight rc=$rc"
[ $rc -eq 0 ] || { log "gate venv still non-compliant; not spending card time"; date -u +%FT%TZ > "$P/run15.done"; exit 1; }

PYTHONPATH="$WT" "$PY" -c "import ttnn, torch, rdkit, pyarrow, assertpy; print(\"ttnn\", getattr(ttnn, \"__version__\", \"?\"), \"torch\", torch.__version__, \"rdkit\", rdkit.__version__, \"pyarrow\", pyarrow.__version__)"
rc=$?
log "import check rc=$rc"
[ $rc -eq 0 ] || { log "the pinned upgrade broke the interpreter; not running the gate"; date -u +%FT%TZ > "$P/run15.done"; exit 1; }

for arm in fast normal; do
  extra=""; [ "$arm" = fast ] && extra="--fast"
  log "gate $arm start on card $CARD, sha $(git rev-parse --short HEAD)"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 7200 "$PY" scripts/release_gate.py --model boltz2 $extra --load-ceiling 40 \
    > "$P/gate15_$arm.log" 2>&1
  rc=$?
  log "gate $arm rc=$rc  (tail: $(tail -3 "$P/gate15_$arm.log" | tr "\n" " | "))"
done
date -u +%FT%TZ > "$P/run15.done"
log "run15 ALL DONE"
