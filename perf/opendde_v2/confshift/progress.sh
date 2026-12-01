#!/usr/bin/env bash
# Every 5 min: which recycle each upstream arm on pc is in (py-spy locals), appended to progress.log.
C=$HOME/conf/opendde-v2/confshift
while pgrep -f up_capture.py >/dev/null; do
  for P in $(pgrep -f "up_capture.py"); do
    arm=$(tr '\0' ' ' < /proc/$P/cmdline | grep -o -- '--round [a-z]*')
    cyc=$(timeout 60 uvx py-spy dump --locals --pid $P 2>/dev/null | grep -m1 -E "^\s+cycle_no:" | tr -d ' ')
    top=$(timeout 60 uvx py-spy dump --pid $P 2>/dev/null | grep -m1 -E "OpenDDE\.[a-z_]+" -o | head -1)
    echo "$(date -u +%FT%TZ) $arm $cyc $top" >> $C/progress.log
  done; sleep 300
done
