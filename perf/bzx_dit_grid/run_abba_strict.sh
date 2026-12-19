#!/bin/bash
# Strict load-gated ABBA for dit_gres_96 + dit_fc12g_b2a_96 (one benchlock acquisition per leg).
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-grid
cd "$WT" || exit 1
PYW=/home/ttuser/tt-bio-dev/env/bin/python3
D=$WT/perf/bzx_dit_grid/out/strict
mkdir -p "$D"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-grid

echo "=== STRICT ABBA START $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) card=2 ==="

PLAN="OFF BOTH BOTH OFF OFF BOTH BOTH OFF OFF BOTH BOTH OFF GRES GRES"
for ARM in $PLAN; do
  for attempt in 1 2 3 4 5; do
    BENCHLOCK_LOAD_WAIT_S=1200 /home/ttuser/.coworker/scripts/benchlock.sh bzx-dit-grid -- \
      $PYW perf/bzx_dit_grid/abba_strict.py leg --arm "$ARM" --dir "$D" \
      --max-load 2.0 --min-clk 1300 --warm 3 --quiet-wait-s 900
    rc=$?
    echo "leg arm=$ARM attempt=$attempt rc=$rc $(date -u +%FT%TZ)"
    [ $rc -eq 0 ] && break
    sleep 180
  done
done

$PYW perf/bzx_dit_grid/abba_strict.py summarize --dir "$D" --out "$D/summary.json"
echo "=== STRICT ABBA DONE $(date -u +%FT%TZ) ==="
