#!/usr/bin/env bash
# rfn-glx-host: ABBA of the served RFD4 path on a whole, otherwise empty Galaxy.
#   busy = every chip in CHIPS serving 336-token b4 jobs at once; quiet = chip $Q alone on the same box.
# Usage (on the lent box, from this tree):  bash perf/rfn_glx_host/run_abba.sh <out_root> [chips] [quiet_chip]
# Refuses to start while anything else holds a Tenstorrent device: the busy arm is the whole box or nothing.
set -u
OUT="${1:?out root}"; CHIPS="${2:-0-31}"; Q="${3:-0}"
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$OUT"; exec >> "$OUT/abba.log" 2>&1
echo $$ > "$OUT/abba.pid"
[ -f "$HOME/japanfold/env.sh" ] && . "$HOME/japanfold/env.sh"
export TT_METAL_CACHE_PATH="$OUT/.metal-cache" PYTHONUNBUFFERED=1 TT_METAL_WATCHER_DISABLE=1
command -v py-spy >/dev/null || python3 -m pip install -q --user py-spy
PY=$(command -v py-spy || echo "$HOME/.local/bin/py-spy")
# ptrace of a sibling needs root where yama ptrace_scope is 1
if [ "$(cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null || echo 0)" != 0 ]; then export PYSPY="sudo -n $PY"; else export PYSPY="$PY"; fi
holders=$(sudo -n fuser /dev/tenstorrent/* 2>/dev/null | tr -s ' ')
if [ -n "$holders" ]; then echo "$(date -u +%FT%TZ) REFUSE: devices held by pids:$holders"; exit 3; fi
snap() {  # host CPU by thread, 60 s into a timed run
  sleep "$2"; top -b -n 1 -w 220 | head -70 > "$1/top.txt"
  ps -eLo pid,tid,pcpu,stat,comm --sort=-pcpu | head -120 > "$1/threads.txt"
}
arm() {  # name chips pyspy-workers
  echo "=== $(date -u +%FT%TZ) START $1 chips=$2 load=$(cut -d' ' -f1-3 /proc/loadavg)"
  mkdir -p "$OUT/$1"
  ( snap "$OUT/$1" 420 & )   # warm round ~5 min on a cold cache, then into the timed jobs
  python3 "$TREE/perf/rfn_glx_host/served_box.py" --out "$OUT" --arm "$1" --chips "$2" --pyspy "$3"
  echo "=== $(date -u +%FT%TZ) END $1 rc=$?"
}
arm busy_a "$CHIPS" 2
arm quiet_a "$Q" 1
arm quiet_b "$Q" 1
arm busy_b "$CHIPS" 2
echo "=== $(date -u +%FT%TZ) ABBA done"
