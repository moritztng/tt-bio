#!/bin/bash
# opendde-v2-trimul512 warm e2e A/B: frozen PROTOCOL inputs, same sha, lever off vs on, one process per arm, 5 warm rounds.
# off = BH normal without trimul_t1_c512 and trimul_t2w (the generic trimul at c_z 512);
# on  = BH normal, which carries trimul_t1_c512 (T1 and T2 fused at c_z 512).
# Usage: trimul512_e2e.sh CARD [after-file] [sizes, default "256 512"]
# telemetry.tsv samples every chip's AICLK/power/board power/temperature each 5 s, so a clock drop on CARD can be told
# apart as the chip's own (its siblings hold their clock under load) or shared.
set -u
card=$1; after=${2:-}; sizes=${3:-"256 512"}
WT=/home/ttuser/.coworker/wt/opendde-v2-trimul512
PY=/home/ttuser/conf/opendde-v2/ttbio-venv/bin/python
IN=/home/ttuser/conf/opendde-v2/fairgpu/inputs/inputs
CK=/home/ttuser/conf/opendde-v2/drop/opendde_v2_rc_bf16.pt
OUT=/home/ttuser/conf/opendde-v2/work/trimul512/e2e-$(git -C $WT rev-parse --short HEAD)
mkdir -p $OUT
if [ -n "$after" ]; then while ! grep -q ALLDONE "$after" 2>/dev/null; do sleep 30; done; fi
(while :; do ~/.local/bin/tt-smi -s 2>/dev/null | python3 $WT/perf/opendde_v2/tele_line.py >> $OUT/telemetry.tsv; sleep 5; done) &
tele=$!
export TT_BIO_OPENDDE_V2_CONFORMERS=/home/ttuser/conf/opendde-v2/fair/ccd_table.npz PYTHONPATH=$WT
BH=$(cd $WT && $PY -c "from tt_bio import opendde as o; print(','.join(sorted(o.BH_NORMAL_LEVERS)))")
cd "$IN" || exit 1
for sz in $sizes; do
  f=$(ls k${sz}_*.json | head -1)
  for arm in off on; do
    if [ $arm = off ]; then L="$BH-trimul_t2w-trimul_t1_c512"; else L="$BH+trimul_t1_c512"; fi
    echo "$L" > $OUT/levers-$arm.txt
    TT_BIO_LEVERS="$L" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card TT_BIO_LEASE_HOLDER=worker:opendde-v2-trimul512 \
      timeout 5400 $PY $WT/perf/mol1/fair/run.py --model opendde-v2 --input $f --size $sz --chips $card --part dev \
      --arm trimul512-$arm --out $OUT/$arm-$sz --rounds 5 --max-attempts 7 --firmware 19.11.0.0 --checkpoint $CK \
      --frozen-msa --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > $OUT/$arm-$sz.log 2>&1
    echo "$arm-$sz rc=$?" >> $OUT/done.txt
  done
done
kill $tele
echo ALLDONE >> $OUT/done.txt
