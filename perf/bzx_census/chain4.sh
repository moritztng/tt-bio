#!/bin/bash
# Generic: chain4.sh PID AFTER_STEP NEXT_LOCKED_STEP. Hand the card from the running chain (pid $1) to the reordered chain.sh without killing a device process:
# once abtrace is done, if the next step is still waiting in benchlock (not acquired), stop the waiter; otherwise
# let the old chain finish. Either way chain.sh then runs every step without a .done marker.
P=$1; O=/home/ttuser/.coworker/wt/bzx-census/perf/bzx_census/out
while kill -0 $P 2>/dev/null && [ ! -f $O/$2.done ]; do sleep 20; done
sleep 45
if kill -0 $P 2>/dev/null && ! grep -q "acquired" $O/$3.log 2>/dev/null; then
  T=$(pgrep -P $P); B=$(for t in $T; do pgrep -P $t; done)
  echo "$(date -u +%FT%TZ) chain3: stopping benchlock waiter chain=$P timeout=$T benchlock=$B" >> $O/chain.log
  kill $P; kill $T $B 2>/dev/null; sleep 5
  rm -f $O/$3.log
fi
while kill -0 $P 2>/dev/null; do sleep 30; done
exec /home/ttuser/.coworker/wt/bzx-census/perf/bzx_census/chain.sh
