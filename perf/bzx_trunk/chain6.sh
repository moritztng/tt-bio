#!/bin/bash
# Step 6: the ws_* family rides ws_swiglu, which does not run at 512 until ws_l1dest lets it write DRAM.
# So A/B each of them ON TOP of ws_l1dest (TT_BIO_LEVERS=+ws_l1dest), where the kernel is actually serving.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
export TT_BIO_LEVERS="+ws_l1dest"
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

for lv in ws_psilu ws_hsplit ws_chain ws_ln_resid; do
  name="wsx_$lv"
  if [ -f "$OUT/$name.done" ]; then echo "[chain6] skip $name"; continue; fi
  echo "[chain6] $name start $(date -u +%FT%TZ)"
  bash "$BL" bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
     --repeat 3 --label "$name" --ab-lever "$lv" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  rc=$?
  echo "[chain6] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
done
echo "[chain6] done $(date -u +%FT%TZ)"
