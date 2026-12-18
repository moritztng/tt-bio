#!/usr/bin/env bash
# rfn-width chain 2, in priority order (it resumes where a booking ran out):
#  out2  336: old w4 vs w8   -- does Blackhole show the Galaxy .33 w8 win (1.1017x) that w16 missed?
#  out3  512: old w2 vs w4, then vs w8 (same fresh old arms) -- where the knee sits at 512
#  out   fills s336_new_w16_a, the arm that died rc=135
T=/home/ttuser/scratch/rfn-width/tree
mkdir -p /home/ttuser/scratch/rfn-width/out3
cp -n /home/ttuser/scratch/rfn-width/out/rfd4_S336.yaml /home/ttuser/scratch/rfn-width/out3/ 2>/dev/null
WIDTHS="336:4:8:16:3" bash "$T/perf/rfd4/width/run_width.sh" 3 /home/ttuser/scratch/rfn-width/out2 "$T"
WIDTHS="512:2:4:16:2 512:2:8:16:2" bash "$T/perf/rfd4/width/run_width.sh" 3 /home/ttuser/scratch/rfn-width/out3 "$T"
bash "$T/perf/rfd4/width/run_width.sh" 3 /home/ttuser/scratch/rfn-width/out "$T"
