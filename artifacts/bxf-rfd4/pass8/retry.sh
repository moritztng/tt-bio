#!/bin/bash
# bxf-rfd4: one supervised retry of the pass-8 window.
#
# The in-flight chain asked for the qb1 benchlock at 09:35:06Z with the default BENCHLOCK_WAIT_S of
# 5400 s, so if worker:bxf-ddev2 still holds the box at 11:05:06Z it exits 75 and the whole window
# is lost with nothing measured. This waits for that chain to exit, and relaunches it ONCE if the
# first leg it owes (stack.json) is not on disk.
#
# Duplicate-launch guard, learned at 09:24Z this morning: two pass-8 chains ran at once, the second
# opened card 0 while the first still held it, and three legs died with DeviceInUseError naming this
# row's own holder identity in a different process. So: one flock, and never start while any
# rfd4_pack process of this row is alive.
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
OUT=$WT/artifacts/bxf-rfd4/pass8
LOG=$OUT/retry.log
WATCH=${1:?pid of the chain to wait for}
cd "$WT" || exit 1
exec 9>"$OUT/.retry.lock"; flock -n 9 || { echo "another supervisor holds the lock" >> "$LOG"; exit 0; }
echo "=== $(date -u +%FT%TZ) supervising pid $WATCH" >> "$LOG"
for _ in $(seq 1 720); do kill -0 "$WATCH" 2>/dev/null || break; sleep 30; done
sleep 20
if pgrep -f "rfd4_pack.py --out $OUT" > /dev/null; then
  echo "=== $(date -u +%FT%TZ) a leg of this row is still running, nothing to retry" >> "$LOG"; exit 0
fi
if [ -s "$OUT/stack.json" ]; then
  echo "=== $(date -u +%FT%TZ) stack.json exists, the window ran; no retry" >> "$LOG"; exit 0
fi
echo "=== $(date -u +%FT%TZ) stack.json missing, relaunching the window on card 0" >> "$LOG"
TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
  BENCHLOCK_WAIT_S=7200 /home/ttuser/.coworker/scripts/benchlock.sh worker:bxf-rfd4 -- \
  bash "$WT/artifacts/bxf-rfd4/pass6/legs.sh" b16 8 16 4 >> "$OUT/run.log" 2>&1
echo "=== $(date -u +%FT%TZ) retry rc=$?" >> "$LOG"
