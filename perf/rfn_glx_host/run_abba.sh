#!/usr/bin/env bash
# rfn-glx-host: ABBA of the served RFD4 path on a whole, otherwise empty Galaxy.
#   busy = every chip in CHIPS serving 336-token b4 jobs at once; quiet = chip $Q alone on the same box.
#   trace = busy with the trunk replayed from a capture (+trunk_trace), the leading fix.
# Usage (on the lent box, from this tree):  bash perf/rfn_glx_host/run_abba.sh <out_root> [chips] [quiet_chip]
# Refuses to start while anything else holds a Tenstorrent device: the busy arm is the whole box or nothing.
set -u
OUT="${1:?out root}"; CHIPS="${2:-0-31}"; Q="${3:-0}"
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$OUT"; exec >> "$OUT/abba.log" 2>&1
echo $$ > "$OUT/abba.pid"
[ -f "$HOME/japanfold/env.sh" ] && . "$HOME/japanfold/env.sh"
# own chip leases, as every lend-pool job (rfn-land run_cell.sh): never JapanFold's lease dir
export TT_BIO_LEASE_DIR="$OUT/leases" TT_BIO_LEASE_HOLDER=rfn-glx-host PYTHONUNBUFFERED=1 TT_METAL_WATCHER_DISABLE=1
mkdir -p "$TT_BIO_LEASE_DIR"
# py-spy into a private dir: the box's python is JapanFold's venv, which a --user install cannot reach and we never touch
PY=$(command -v py-spy || echo "$OUT/pyspy/bin/py-spy")
[ -x "$PY" ] || python3 -m pip install -q --target "$OUT/pyspy" py-spy
# ptrace of a sibling needs root where yama ptrace_scope is 1
if [ "$(cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null || echo 0)" != 0 ]; then export PYSPY="sudo -n $PY"; else export PYSPY="$PY"; fi
holders=$(sudo -n fuser /dev/tenstorrent/* 2>/dev/null | tr -s ' ')
if [ -n "$holders" ]; then echo "$(date -u +%FT%TZ) REFUSE: devices held by pids:$holders"; exit 3; fi
arm() {  # name chips pyspy-workers [TT_BIO_LEVERS]
  echo "=== $(date -u +%FT%TZ) START $1 chips=$2 levers=${4:-} load=$(cut -d' ' -f1-3 /proc/loadavg)"
  TT_BIO_LEVERS="${4:-}" python3 "$TREE/perf/rfn_glx_host/served_box.py" --out "$OUT" --arm "$1" --chips "$2" --pyspy "$3"
  echo "=== $(date -u +%FT%TZ) END $1 rc=$?"
}
# B Q T T Q B: busy vs quiet names the per-call host cost, and the traced busy arms (bracketed by both) test the
# leading fix on the same box: a replayed trunk enqueues no per-op Python, which is the cost a busy host grows.
arm busy_a "$CHIPS" 2
arm quiet_a "$Q" 1
arm trace_a "$CHIPS" 2 +trunk_trace
arm trace_b "$CHIPS" 2 +trunk_trace
arm quiet_b "$Q" 1
arm busy_b "$CHIPS" 2
echo "=== $(date -u +%FT%TZ) ABBA done"
