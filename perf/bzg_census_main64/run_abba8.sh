#!/bin/bash
# bzg-census-main64: 8-pair locked B=8 ABBA of +pair_trans_pb with the SFPU-init fix.
# The 4-pair run (out/grade_fix/abba_ptpb_fix.json) read +0.0010 s/fold against a +-0.02 s per-pair
# spread, so 8 pairs decide whether the pre-fix -0.0512 was real.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
RUN=$ROOT/out/abba8
mkdir -p "$RUN"
bash "$GUARD" || { echo "guard tripped at launch" >> "$RUN/runner.log"; exit 9; }
date -u +%FT%TZ > "$RUN/START"
cd "$TREE"
"$PY" perf/bzg_census_main64/abba_b8.py --mode abba --repo-a "$TREE" --repo-b "$TREE" \
    --chip 16 --cores 16,48 --batch 8 --pairs 8 --max-load 24 --quiet-wait 300 --guard "$GUARD" \
    --levers "+pair_trans_pb" --out "$RUN/abba8.json" > "$RUN/abba8.log" 2>&1
echo "rc=$?" > "$RUN/RC"
date -u +%FT%TZ > "$RUN/ALL_DONE"
