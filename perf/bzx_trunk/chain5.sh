#!/bin/bash
# Step 5: confirm the two winners at 4 ABBA pairs, and measure them as a stack.
#  ws4   : ws_l1dest alone, 4 pairs (the sweep ran 2, and pair 0 carried the fused kernel's first compile)
#  t1_ws : ws_l1dest on top of trimul_t1 (TT_BIO_LEVERS=+trimul_t1), the stack's marginal gain
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

run () {
  local name=$1 lv=$2
  if [ -f "$OUT/$name.done" ]; then echo "[chain5] skip $name"; return 0; fi
  echo "[chain5] $name start $(date -u +%FT%TZ)"
  bash "$BL" bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
     --repeat 4 --label "$name" --ab-lever "$lv" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain5] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  local f
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
  return 0
}

run ws4 ws_l1dest
TT_BIO_LEVERS="+trimul_t1" run t1_ws ws_l1dest
echo "[chain5] done $(date -u +%FT%TZ)"
