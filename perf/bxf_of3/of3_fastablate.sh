#!/usr/bin/env bash
# bxf-of3: WHICH fast lever puts the batched fold 5.44 A away from the solo fold?
#
# Normal mode passes the same four-arm gate at 0.226 A and fast fails at 5.439 A, so the defect is a
# fast-only lever meeting the member axis. Ablated one at a time, in the order they touch the
# sampler: edm_device (the EDM step moves to the card), then the DiT pair-bias mask dtypes, then the
# bfp8 DiT weights. Each leg is the same four arms, so a leg that reads like normal mode names the
# lever.
#
# Waits for the B ladder to release card 1.
set -u
CARD=${CARD:-1}
LAND=/home/ttuser/.coworker/wt/bxf-of3-land
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/fastablate1219; mkdir -p "$O"; L=$O/run.log
for _ in $(seq 1 240); do [ -f "$WT/artifacts/bxf-of3/bindep1219/DONE-ladder-fast" ] && break; sleep 30; done
exec 9>/tmp/bxf-of3-fastablate.lock
flock -n 9 || { echo "another copy holds the ablation lane"; exit 0; }
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_METAL_CACHE=$LAND/.metal-cache-c$CARD PYTHONPATH=
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
cd "$LAND" || exit 3
for lv in edm_device dit_mask16 dit_mask8 dit_b8 dit_kc; do
  echo "$(date -u +%FT%TZ) start fast-$lv tree=$(git rev-parse --short HEAD)" >> "$L"
  TT_BIO_LEVERS="fast-$lv" timeout 5400 "$PY" "$WT/perf/bxf_of3/batch_indep.py" --tree "$LAND" \
    --data /home/ttuser/spd-data --x 28VJ_512 \
    --mates1 9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512 \
    --mates2 9TH6_512,9TY2_512,9W3L_512,9W89_512,9LLG_512 \
    --unbucketed 9HL2_256 --fast --out "$O/no-$lv.json" > "$O/no-$lv.log" 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end fast-$lv rc=$rc $(python3 -c "
import json,sys
try:
    d=json.load(open('$O/no-$lv.json'))
    b=d['arms']['batch1']
    print(d['verdict'], round(b.get('aligned_rmsd_A',0),4), 'A aligned', round(b.get('max_dev_A',0),3), 'A max')
except Exception as e: print('no json', e)
")" >> "$L"
done
touch "$O/DONE"
