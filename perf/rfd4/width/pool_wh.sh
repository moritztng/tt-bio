#!/usr/bin/env bash
# mem: 24
# cap: 2400
# rfn-width on a Wormhole lend-pool chip: one cell an invocation, idempotent via <label>.done, so a
# recalled chip (SIGINT rc 130) costs the cell it was in and nothing before it.
# The pool exports $CHIP. Cells: the default width today against the width priced on T1's real DRAM
# share, whole designs, ABBA, AICLK sampled during every batch by fair/run.py.
set -uo pipefail
R=/home/ttuser/rfn/rfn-width
source /home/ttuser/japanfold/env.sh
export TT_VISIBLE_DEVICES="$CHIP"
export PY="${PY:-$(command -v python3)}" W="${W:-/home/ttuser/rfd4-bundle}" IN="$R/out" PART=wh-dev
# Cells sized so one arm stays near the pool's ~5 min: 336 b8 (4 -> 8), 512 b4 (2 -> 4), 256 b16 (8 -> 16).
export WIDTHS="${WIDTHS:-336:4:8:8:2 512:2:4:4:2 256:8:16:16:2}"
exec bash "$R/tree/perf/rfd4/width/run_width.sh" "$CHIP" "$R/out" "$R/tree"
