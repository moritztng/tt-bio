#!/usr/bin/env bash
# Bit-exactness smoke of L1b+L5 on the tree merged with main d262c83c2 (atom-fuse S7), card 2, not timed.
# Same-protein A/B (both levers, 2 ABBA pairs) then the 8-case smoke_verify (sizes, modes, cross-protein, DRAM).
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT="$WT/perf/bzx_trunk_trace"
cd "$WT" || exit 1
export PYTHONPATH="$WT" TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace
echo "=== SMOKE d262 $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) load=$(cut -d" " -f1 /proc/loadavg) ==="
timeout 1200 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace --repeat 2 \
  --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST" \
  --label smoke_d262 --out "$OUT/smoke_d262.json"; rc=$?
echo "$(date -u +%TZ) ab rc=$rc"
timeout 3000 "$PY" "$OUT/smoke_verify.py"; rc=$?
echo "$(date -u +%TZ) verify rc=$rc"
date -u +%FT%TZ > "$OUT/SMOKE_D262_DONE"
