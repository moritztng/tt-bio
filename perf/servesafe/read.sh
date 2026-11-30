#!/bin/bash
# read.sh: one line a cell attempt: name, chip, rc, wall, AICLK median of the opened node, timeout lines, fold walls.
cd ~/spd/rfn-servesafe/out 2>/dev/null || exit 0
for o in */; do o=${o%/}
  n=$(sed 's#.*/##' $o/cell/nodes.txt 2>/dev/null | head -1)
  clk=$(awk -v n="$n" '$2==n{print $3}' $o/cell/aiclk.tsv 2>/dev/null | sort -n | awk '{a[NR]=$1} END{if(NR) print a[int((NR+1)/2)]"/"a[1]}')
  wall=$(awk 'NR==1{s=$1} END{print int($1-s)}' $o/cell/aiclk.tsv 2>/dev/null)
  echo "$o chip=$(cat $o/chip 2>/dev/null) rc=$(cat $o/rc 2>/dev/null || echo running) wall=${wall}s aiclk_med/min=$clk load=$(tail -1 $o/cell/aiclk.tsv 2>/dev/null | cut -f4) timeouts=$(grep -c 'TIMEOUT: device' $o/cell/harness.log 2>/dev/null)"
  grep -h -o '"\(cold\|warm\)[a-z_]*": [0-9.\[\], ]*' $o/result.json 2>/dev/null | head -4 | sed 's/^/    /'
  [ -f $o/calls.jsonl ] && tail -2 $o/calls.jsonl | cut -c1-220 | sed 's/^/    /'
done
