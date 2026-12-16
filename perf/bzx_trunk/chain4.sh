#!/bin/bash
# Step 4: a sweep of the trunk levers that exist in tt-bio but are NOT in Boltz-2s Blackhole NORMAL set.
# Each is one A/B of 2 ABBA pairs on the page cell, under benchlock, card 0, digest recorded.
# Cheap by design: the aim is to find which already-built kernels are worth a grade, not to tune one.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

for lv in triatt_tail_zt ws_psilu ws_hsplit triatt_head_groups apb_qkvg triatt_sdpa_tail ws_chain triatt_pack_grid; do
  name="sw_$lv"
  [ -f "$OUT/$name.done" ] && { echo "[chain4] skip $name"; continue; }
  echo "[chain4] $name start $(date -u +%FT%TZ)"
  bash /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py \
     --model boltz2 --tree "$WT" --size 512 --repeat 2 --label "$name" \
     --ab-lever "$lv" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  rc=$?
  echo "[chain4] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
done
echo "[chain4] done $(date -u +%FT%TZ)"
