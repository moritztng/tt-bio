#!/bin/bash
# dit_gres end-to-end smoke on one qb2 chip (numerics, hit count; no timing claim): smoke.sh CARD OUT [SIZE:INPUT].
# Books CARD through book.py add, runs perf/opendde-v2/idle/run.sh (cold + 1 warm) for base (normal) then on
# (normal+dit_gres), drops the booking. folds.jsonl per arm carries coords sha256 and dit_gres [served, declined].
set -u
C=$1; OUT=$2; SZ=${3:-256:k256_5sak.json}; T=$(cd "$(dirname "$0")/../../.." && pwd)
B="python3 $HOME/spd/feed/book.py"; O_=fleet-opendde-v2-wc-dres-s$C
umask 077; mkdir -p "$OUT"; exec >> "$OUT/smoke.log" 2>&1
echo "waiter pid $$ card $C tree $(git -C $T rev-parse --short HEAD) $(date -u +%FT%TZ)"
busy() { $B active $C --except $O_ >/dev/null || fuser /dev/tenstorrent/$C >/dev/null 2>&1; }
while :; do
  s=$($B add $O_ $C ${DUR:-2400} --note "wc-dres dit_gres e2e smoke (numerics)" | cut -d' ' -f1)
  [ -n "$s" ] || { echo "book.py add failed"; exit 2; }
  [ $(date -u +%s) -ge $s ] && ! busy && break
  echo "wait card $C $(date -u +%FT%TZ): booking $(date -u -d @$s +%FT%TZ)"; sleep 60
done
export TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-dres
for arm in base on; do
  if [ $arm = on ]; then export TT_BIO_LEVERS=normal+dit_gres; else unset TT_BIO_LEVERS; fi
  WARM_OVERRIDE=1 PROBE=0 bash "$T/perf/opendde-v2/idle/run.sh" "$C" "$OUT/$arm" "$SZ"; echo "$arm rc=$? $(date -u +%FT%TZ)"
done
$B rm $O_; echo "smoke done $(date -u +%FT%TZ)"
