#!/bin/bash
# bzx-trunk-roof chain16 (card 2): R3, apb_ln (attention pair bias LN + projection in one kernel, triatt_ln.ln_proj)
# fold A/B on the BH normal set (now with triatt_tail_t_pipe) + trimul_t1 + ws_l1dest, 5 pairs; CA RMSD vs off.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
OUT=$WT/perf/bzx_roof/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
while pgrep -f "perf/bzx_roof/chain15.sh" >/dev/null; do sleep 20; done
mkdir -p "$OUT/keep"
name=r3_apbln
[ -f "$OUT/$name.done" ] && exit 0
echo "[chain16] $name start $(date -u +%FT%TZ)"
rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
TT_BIO_LEVERS="+trimul_t1,+ws_l1dest" bash "$BL" worker:bzx-trunk-roof -- timeout 2400 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
   --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" --trace --repeat 5 --ab-lever apb_ln > "$OUT/$name.log" 2>&1
rc=$?
echo "[chain16] $name rc=$rc $(date -u +%FT%TZ)"
[ $rc -eq 0 ] && touch "$OUT/$name.done"
for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
  [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
done
"$PY" -I perf/bzx_roof/ca_rmsd.py "$OUT/keep" "$name" > "$OUT/${name}_rmsd.json" 2>&1
echo "[chain16] done $(date -u +%FT%TZ)"
