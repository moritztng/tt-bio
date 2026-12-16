#!/bin/bash
# Bring this row's chips back: reset one chip at a time, give the ARC time, read the heartbeat from sysfs
# (/sys/class/tenstorrent/tenstorrent!<node>/tt_heartbeat; 4294967295 = ARC dead). Chip n -> node n-8 here.
export PATH=/home/ttuser/bzg/env/bin:$PATH
cd /home/ttuser/bzg/bzg-batch-grade
hb() { cat /sys/class/tenstorrent/tenstorrent\!$1/tt_heartbeat 2>/dev/null; }
for pass in 1 2 3; do
  for c in 24 25 26 27 28 29 30 31; do
    n=$((c - 8))
    [ "$(hb $n)" = 4294967295 ] || { echo "$(date -u +%FT%TZ) chip $c alive (hb $(hb $n))"; continue; }
    flock -x /tmp/bzg-chip-$c.lock flock -x /tmp/bzg-reset.lock \
      bash -c "timeout 300 tt-smi -r $c >> /home/ttuser/bzg/bzg-batch-grade/reset_c$c.log 2>&1"
    sleep 30
    echo "$(date -u +%FT%TZ) pass $pass chip $c hb=$(hb $n)"
  done
done
echo "$(date -u +%FT%TZ) final: $(for c in 24 25 26 27 28 29 30 31; do printf '%s:%s ' $c $(hb $((c-8))); done)"
