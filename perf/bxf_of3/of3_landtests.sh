#!/usr/bin/env bash
# bxf-of3: the land branch's OpenFold3 tests. CPU suites now, device suites when a card frees.
set -u
LAND=/home/ttuser/.coworker/wt/bxf-of3-land
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/landtests; mkdir -p "$O"
cd "$LAND" || exit 3
export PYTHONPATH=
echo "$(date -u +%FT%TZ) CPU suites tree=$(git rev-parse --short HEAD)" > "$O/cpu.log"
timeout 3600 "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_of3_wiring_matches_openfold3.py tests/test_clipping_matches_openfold3.py \
  tests/test_openfold3_host_inputs.py tests/test_openfold3_conformer_seed.py \
  tests/test_openfold3_program_cache.py >> "$O/cpu.log" 2>&1
rc=$?; echo "$(date -u +%FT%TZ) CPU rc=$rc $(tail -2 "$O/cpu.log" | tr '\n' ' ')" >> "$O/run.log"
touch "$O/DONE-cpu"
