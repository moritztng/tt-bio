#!/bin/bash
# bzx-trunk-fusion measurement chain. One step at a time, each under benchlock, card 0.
# Rerun-safe: a step whose .done marker exists is skipped.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
cd "$WT" || exit 1

step () {   # step <name> <args...>
  local name=$1; shift
  [ -f "$OUT/$name.done" ] && { echo "[chain] skip $name (done)"; return 0; }
  echo "[chain] $name start $(date -u +%FT%TZ)"
  bash "$BL" bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" \
     --size 512 --label "$name" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  return $rc
}

PH=tt_bio.tenstorrent:TriangleMultiplication._multiply,tt_bio.tenstorrent:TriangleAttention._attend_pair,tt_bio.tenstorrent:Transition._transition,tt_bio.tenstorrent:Transition._weight_stationary,tt_bio.tenstorrent:AttentionPairBias.__call__,tt_bio.tenstorrent:OuterProductMean.__call__

step split_normal --repeat 2 --phases "$PH"
step t1_normal --repeat 4 --ab-lever trimul_t1
echo "[chain] done $(date -u +%FT%TZ)"
