#!/bin/bash
# Phase 1: 160 W burned-ms census + diffusion bubble + DiT op burn + steady cell across all 8 booked chips.
set -u
D=/home/ttuser/bzg/bzg-census82
T=$D/tt-bio
R=$T/perf/bzg_census82/run_chip.sh
export BZG_DIR=$D
mkdir -p "$D/out" "$D/metal-cache" "$D/work"

B="--reps 2 --top 40 --burn-s 3 --scope all"
# Chips 0, 6: B=8 burned-ms census
bash "$R" burn_b8_c0 0 perf/bzg_census82/opburn82.py --batch 8 $B --out "$D/out/burn_b8_c0.json" &
bash "$R" burn_b8_c6 6 perf/bzg_census82/opburn82.py --batch 8 $B --out "$D/out/burn_b8_c6.json" &
# Chips 1, 2: width-16 (diff_lanes) burned-ms census
bash "$R" burn_b16_c1 1 perf/bzg_census82/opburn82.py --batch 16 $B --out "$D/out/burn_b16_c1.json" &
bash "$R" burn_b16_c2 2 perf/bzg_census82/opburn82.py --batch 16 $B --out "$D/out/burn_b16_c2.json" &
# Chips 7, 13: width-16 lanes_bubble + B=8 step_bubble
( bash "$R" lanes_b16_c7 7 perf/bzg_census82/lanes_bubble.py --batch 16 --out "$D/out/lanes_b16_c7.json"
  bash "$R" step_b8_c7 7 perf/bzg_census_main78/step_bubble.py --batch 8 --out "$D/out/step_b8_c7.json" ) &
bash "$R" lanes_b16_c13 13 perf/bzg_census82/lanes_bubble.py --batch 16 --out "$D/out/lanes_b16_c13.json" &
# Chip 15: inside-trace B=8 DiT op burn at 160 W (post-#82 HiFi2/bfp8 + bzx-dit-roof)
bash "$R" dit_burn_c15 15 perf/bzg_census82/diff_census.py --batch 8 --reps 2 --arms plain,ops,burn --top 30 --burn-s 3.0 --out "$D/out/dit_burn_c15.json" &
# Chip 29: steady-state 160 W cell1 baseline (width-16 then width-8, no timing-lock contention)
( bash "$R" cell_w16_c29 29 perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 240 --threads 2 --work-dir "$D/work/cell_w16_c29" --out "$D/out/cell_w16_c29.json"
  bash "$R" cell_w8_c29 29 perf/bzg_cell1/cell1.py --width 8 --warmup 2 --duration-s 240 --threads 2 --work-dir "$D/work/cell_w8_c29" --out "$D/out/cell_w8_c29.json" ) &

wait
date -u +%FT%TZ > "$D/out/phase1.done"
