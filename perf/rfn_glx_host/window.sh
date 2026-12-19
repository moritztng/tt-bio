#!/usr/bin/env bash
# One whole-box window on an SPD-lent Galaxy, under spd-galaxy's 12-19 grant
# (state/rfn/note-spd-galaxy-to-rfn-glx-host-wholebox-1219.md): PAUSE the pool, let its running jobs end (never kill
# them), run the ABBA on every healthy chip, and lift the PAUSE on any exit so the pool refills.
# Usage (on the box, detached):  setsid nohup bash perf/rfn_glx_host/window.sh <out_root> &
set -u
OUT="${1:?out root}"; HERE="$(cd "$(dirname "$0")" && pwd)"; P="$HOME/spd/pool"
mkdir -p "$OUT"; echo $$ > "$OUT/window.pid"
log() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/window.log"; }
if [ -e "$P/PAUSE" ]; then log "REFUSE: pool already paused by someone else: $(cat "$P/PAUSE" 2>/dev/null)"; echo 4 > "$OUT/window.rc"; exit 4; fi
echo "rfn-glx-host $(date -u +%FT%TZ)" > "$P/PAUSE"
trap 'rc=$?; rm -f "$P/PAUSE"; log "PAUSE lifted rc=$rc"; echo $rc > "$OUT/window.rc"' EXIT
trap 'exit 130' INT TERM
log "PAUSE set; waiting for pool jobs and device holders to end"
running() { ls "$P/running" 2>/dev/null | awk '/\.sh$/ {r[$0]} /\.sh\.end$/ {delete r[substr($0, 1, length($0) - 4)]} END {print length(r)}'; }
for _ in $(seq 1 66); do  # pool jobs cap at <= 50 min
  [ "$(running)" = 0 ] && [ -z "$(sudo -n fuser /dev/tenstorrent/* 2>/dev/null | tr -d ' ')" ] && break
  sleep 50
done
[ "$(running)" = 0 ] || { log "GIVE UP: $(running) pool jobs still running after 55 min"; exit 5; }
# healthy chips: every UMD id the box has, minus spd-galaxy's fences
chips=""
for n in /sys/class/tenstorrent/tenstorrent\!*; do
  u=${n##*!}; [ -e "$HOME/spd/locks/chip$u.BAD" ] || chips="$chips,$u"
done
chips=$(echo "${chips#,}" | tr ',' '\n' | sort -n | paste -sd,)
quiet=${chips%%,*}
log "ABBA start chips=$chips quiet=$quiet"
# Own process group, so the 100 min cap reaches the harness and its workers.
setsid bash "$HERE/run_abba.sh" "$OUT" "$chips" "$quiet" & A=$!
# TERM, not INT: the ABBA is a background job of this non-interactive shell, so it and its arms start with SIGINT
# ignored (12-19: an INT reached nothing). served_box turns TERM into a clean stop that closes its workers' chips.
( sleep 6000; kill -TERM -- -"$A" 2>/dev/null && log "100 min cap: SIGTERM to the ABBA" ) & W=$!
wait "$A"; rc=$?; kill "$W" 2>/dev/null
log "ABBA end rc=$rc"
