#!/bin/bash
set -euo pipefail
P=/home/ttuser/bzg/bzg-census82
bash /home/ttuser/bzg/census/guard.sh
R="$P/tt-bio/perf/bzg_census82/run_chip.sh"
O="$P/out"
W="$P/work"
mkdir -p "$O" "$W"
setsid bash "$R" p1b_cell_c0  0  perf/bzg_census82/probe_cell_gap.py --width 16 --rounds 3 --work-dir "$W/p1b_cell_c0" --out "$O/p1b_cell_c0.json" > "$O/p1b_cell_c0.wrap" 2>&1 < /dev/null &
setsid bash "$R" p1b_cell_c29 29 perf/bzg_census82/probe_cell_gap.py --width 16 --rounds 3 --work-dir "$W/p1b_cell_c29" --out "$O/p1b_cell_c29.json" > "$O/p1b_cell_c29.wrap" 2>&1 < /dev/null &
setsid bash "$R" p1b_dit_c1   1  perf/bzg_census82/probe_dit82.py --batch 8 --steps 120 --rounds 2 --out "$O/p1b_dit_c1.json" > "$O/p1b_dit_c1.wrap" 2>&1 < /dev/null &
setsid bash "$R" p1b_dit_c13  13 perf/bzg_census82/probe_dit82.py --batch 8 --steps 120 --rounds 2 --out "$O/p1b_dit_c13.json" > "$O/p1b_dit_c13.wrap" 2>&1 < /dev/null &
setsid bash "$R" p1b_pers_c2  2  perf/bzg_census82/probe_persist82.py --out "$O/p1b_pers_c2.json" > "$O/p1b_pers_c2.wrap" 2>&1 < /dev/null &
setsid bash "$R" p1b_prof_c6  6  perf/bzg_census82/probe_host_prof.py --n 16 --out "$O/p1b_prof_c6.json" > "$O/p1b_prof_c6.wrap" 2>&1 < /dev/null &
setsid bash "$R" p1b_stg_c7   7  perf/bzg_census82/probe_stages82.py --out "$O/p1b_stg_c7.json" > "$O/p1b_stg_c7.wrap" 2>&1 < /dev/null &
setsid bash "$R" p1b_xfer_c15 15 perf/bzg_census82/probe_xfer82.py --out "$O/p1b_xfer_c15.json" > "$O/p1b_xfer_c15.wrap" 2>&1 < /dev/null &
echo "launched 8 p1b jobs at $(date -u +%FT%TZ)" > "$O/p1b_launched.txt"
