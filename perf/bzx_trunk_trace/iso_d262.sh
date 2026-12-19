#!/usr/bin/env bash
# Isolate which lever produces non-finite coords on the d262 merge: L1b alone, then L5 alone (card 2, untimed).
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT="$WT/perf/bzx_trunk_trace"
cd "$WT" || exit 1
export PYTHONPATH="$WT" TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace
for leg in l1b l5; do
  if [ $leg = l1b ]; then F="tt_bio.boltz2:_B2_FAST_DIFF_HOST=0"; A="tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"
  else F="tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE=0"; A="tt_bio.boltz2:_B2_FAST_DIFF_HOST"; fi
  echo "=== ISO $leg $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1 /proc/loadavg) ==="
  ISO_FORCE="$F" timeout 1200 "$PY" "$OUT/iso_run.py" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" \
    --size 512 --trace --repeat 1 --ab-attr "$A" --label "iso_$leg" --out "$OUT/iso_$leg.json"
  rc=$?; echo "$(date -u +%TZ) iso_$leg rc=$rc"
done
date -u +%FT%TZ > "$OUT/ISO_DONE"
