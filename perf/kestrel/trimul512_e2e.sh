#!/bin/bash
# kestrel-trimul512 warm e2e A/B: frozen PROTOCOL inputs, same sha, lever off vs on, one process per arm, 5 warm rounds.
# off = Kestrel's BH normal set without trimul_t2w (the generic trimul at c_z 512, as conf/kestrel runs it);
# on  = BH normal + trimul_t1_c512 (T1 and T2 fused at c_z 512). Usage: trimul512_e2e.sh CARD [after-file]
set -u
card=$1; after=${2:-}
WT=/home/ttuser/.coworker/wt/kestrel-trimul512
PY=/home/ttuser/conf/kestrel/ttbio-venv/bin/python
IN=/home/ttuser/conf/kestrel/fairgpu/inputs/inputs
CK=/home/ttuser/conf/kestrel/drop/opendde_v2_rc_bf16.pt
OUT=/home/ttuser/conf/kestrel/work/trimul512/e2e-$(git -C $WT rev-parse --short HEAD)
mkdir -p $OUT
if [ -n "$after" ]; then while ! grep -q ALLDONE "$after" 2>/dev/null; do sleep 30; done; fi
export TT_BIO_KESTREL_CONFORMERS=/home/ttuser/conf/kestrel/fair/ccd_table.npz PYTHONPATH=$WT
BH=$(cd $WT && $PY -c "from tt_bio import opendde as o; print(','.join(sorted(o.BH_NORMAL_LEVERS)))")
cd "$IN" || exit 1
for f in k256_5sak.json k512_9fm7.json; do
  sz=$(echo "$f" | sed -E 's/k([0-9]+)_.*/\1/')
  for arm in off on; do
    if [ $arm = off ]; then L="$BH-trimul_t2w"; else L="$BH+trimul_t1_c512"; fi
    echo "$L" > $OUT/levers-$arm.txt
    TT_BIO_LEVERS="$L" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=2,$card TT_BIO_LEASE_HOLDER=worker:kestrel-trimul512 \
      timeout 5400 $PY $WT/perf/mol1/fair/run.py --model kestrel --input $f --size $sz --chips $card --part dev \
      --arm trimul512-$arm --out $OUT/$arm-$sz --rounds 5 --max-attempts 7 --firmware 19.11.0.0 --checkpoint $CK \
      --frozen-msa --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > $OUT/$arm-$sz.log 2>&1
    echo "$arm-$sz rc=$?" >> $OUT/done.txt
  done
done
echo ALLDONE >> $OUT/done.txt
