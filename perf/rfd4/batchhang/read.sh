#!/bin/bash
# read.sh  (run on the Galaxy box)  one line per soak arm: cells, hung cells, batched calls returned, chips that hung;
# then the stuck kernel of every hang that tt-triage named.
cd ~/spd/rfn-batchhang/out || exit 1
for arm in $(ls | sed 's/-[0-9]*\.[0-9]*$//' | sort -u); do
  cells=0 hung=0 calls=0 recalled=0 chips=
  for o in $arm-*/; do [ -f $o/calls.jsonl ] || continue  # mkab.sh cells: readab.py
    rc=$(cat $o/rc 2>/dev/null); [ "$rc" = 130 ] && { recalled=$((recalled + 1)); continue; }
    cells=$((cells + 1)); calls=$((calls + $(grep -c '"done", "phase": "\(compile\|warm\)"' $o/calls.jsonl)))
    [ -f $o/hang ] && { hung=$((hung + 1)); chips="$chips $(cat $o/chip)"; }
  done
  echo "$arm cells=$cells hung=$hung batched_calls_returned=$calls recalled=$recalled hung_chips:$chips"
done
for o in */; do [ -s $o/names.txt ] && { echo "== $o"; cut -c1-300 $o/names.txt; }; done
