#!/bin/bash
# One device probe under perf/opendde_v2 on one qb2 chip: unit.sh CARD OUT DIR/SCRIPT.py [ARGS ...]. Books CARD through
# book.py add (never take), waits for the window and a free card, runs the probe from this tree with OUT/<script>.jsonl
# as its first argument, drops the booking. Launch detached (setsid nohup). Env: OWNER, DUR (s), TMO (s), NOTE.
set -u
C=$1; OUT=$2; SCR=$3; N_=$(basename "${SCR%.py}"); shift 3; T=$(cd "$(dirname "$0")/../../.." && pwd)
K=$HOME/conf/opendde-v2; PY=$K/ttbio-venv/bin/python; B="python3 $HOME/spd/feed/book.py"; O_=${OWNER:-opendde-v2-wc-dsdpa}
mkdir -p "$OUT"; exec >> "$OUT/run.log" 2>&1
echo "waiter pid $$ card $C tree $(cat $T/.sha 2>/dev/null) $SCR $(date -u +%FT%TZ)"
busy() { $B active $C --except $O_ >/dev/null || fuser /dev/tenstorrent/$C >/dev/null 2>&1; }
t0=$(date -u +%s)
while :; do
  s=$($B add $O_ $C ${DUR:-600} --note "${NOTE:-wc-dsdpa module probe $SCR, one chip}" | cut -d' ' -f1)
  [ -n "$s" ] && [ $(date -u +%s) -ge $s ] && ! busy && break
  [ $(( $(date -u +%s) - t0 )) -ge ${WAIT_MAX:-43200} ] && { echo "gave up waiting"; $B rm $O_; exit 3; }
  echo "wait card $C $(date -u +%FT%TZ): booking $([ -n "$s" ] && date -u -d @$s +%FT%TZ || echo refused, a cardblock stands)"; sleep 30
done
echo "start $(date -u +%FT%TZ)"
L=$(readlink -f $(ls $HOME/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
flock -w 300 9 || { echo "lock busy $(date -u +%FT%TZ)"; $B rm $O_; exit 75; }
export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$O_
cd "$OUT" && PYTHONPATH=$T timeout -s INT ${TMO:-540} $PY "$T/perf/opendde_v2/$SCR" "$OUT/$N_.jsonl" "$@" > "$OUT/$N_.log" 2>&1 9>&-
echo "unit rc=$? $(date -u +%FT%TZ)"
$B rm $O_
