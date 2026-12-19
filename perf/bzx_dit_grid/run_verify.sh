#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-grid
cd "$WT" || exit 1
OUTD=$WT/perf/bzx_dit_grid/out
mkdir -p "$OUTD"
PYW=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-grid

echo "=== VERIFY START $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) card=2 load=$(cut -d  -f1-3 /proc/loadavg) ==="

echo "--- [1/4] CLOCKED MICROBENCH (ln_split HiFi2 + 96c LoFi/bfp4) ---"
timeout 300 $PYW perf/bzx_dit_grid/probe_clocked.py
echo "probe_clocked rc=$? $(date -u +%FT%TZ)"

echo "--- [2/4] MULTI-SIZE BIT-EXACT PARITY SMOKES (256..1024 + 512 fast) ---"
timeout 3600 $PYW perf/bzx_dit_grid/verify_suite.py smokes --out "$OUTD/size_smokes.json"
echo "smokes rc=$? $(date -u +%FT%TZ)"

echo "--- [3/4] BENCHLOCKED TRACED ABBA (n=6, load<2.0, AICLK>=1300) ---"
for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
  BENCHLOCK_LOAD_WAIT_S=1800 /home/ttuser/.coworker/scripts/benchlock.sh bzx-dit-grid -- \
    $PYW perf/bzx_dit_grid/verify_suite.py abba --max-load 2.0 --out "$OUTD/abba_bitexact.json"
  rc=$?
  echo "abba attempt=$attempt rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && break
  [ $rc -eq 75 -o $rc -eq 76 ] || break
  sleep 120
done

echo "--- [4/4] BENCHLOCKED GATED PRECISION SCREEN (f32, fpu, lofi, fpu_lofi) ---"
for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
  BENCHLOCK_LOAD_WAIT_S=1800 /home/ttuser/.coworker/scripts/benchlock.sh bzx-dit-grid -- \
    $PYW perf/bzx_dit_grid/verify_suite.py gated --max-load 2.0 --out "$OUTD/gated_screen.json"
  rc=$?
  echo "gated attempt=$attempt rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && break
  [ $rc -eq 75 -o $rc -eq 76 ] || break
  sleep 120
done

echo "=== VERIFY DONE $(date -u +%FT%TZ) ==="
