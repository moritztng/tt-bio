#!/bin/bash
# Diffusion-loop census on one Wormhole Galaxy chip, as a pool job (pool.sh sets CHIP and holds the chip's flock).
# Per size: arm T = the fold with --trace and probe.py (sections, attention cores, eager vs traced step, WCDIFF_VARIANTS),
# arm E = the shipped fold (no trace, probe off) for its per-fold loop wall, arm Q = E plus dit_qkvf (the fp32 DiT's
# attention as one program, as BH normal and WH fast run it). E and Q run twice, interleaved, under an explicit
# TT_BIO_LEVERS so both read the same set but for the one lever. Same chip, same process layout, 1 cold + 1 warm.
# usage: wh_job.sh OUT   env: K (kit: checkpoint, ccd_table.npz, inputs/, fw), SIZES, WCDIFF_VARIANTS
set -u
OUT=$1; TREE=$(cd "$(dirname "$0")/../../.." && pwd)
K=${K:-$HOME/conf/opendde-v2/fair-tt}; CKPT=$K/opendde_v2_rc_bf16.pt; INP=${INP:-$K/inputs}
SIZES=${SIZES:-"512:k512_9fm7.json 256:k256_5sak.json"}
WORK=recycling_steps=10,sampling_steps=200,diffusion_samples=5
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-opendde-v2-wc-diffusion} TT_BIO_OPENDDE_V2_CONFORMERS=$K/ccd_table.npz
export WCDIFF_VARIANTS=${WCDIFF_VARIANTS:-"dit_qkvf:+ dit_kl1:+ dit_kc:+ dit_mask_chain:+"}
ARMS=${ARMS:-"T E Q E2 Q2"}
LEV_E=$(cd $TREE && python -c "import tt_bio.opendde as O; print(','.join(sorted(O.NORMAL_LEVERS - {'dit_qkvf'})))") || exit 4
fw=$(cat $K/fw 2>/dev/null || echo unknown)
say "start $(hostname) chip $CHIP tree $(cat $TREE/REVISION 2>/dev/null) variants $WCDIFF_VARIANTS"
cd $INP || exit 3
for sz in $SIZES; do
  S=${sz%%:*}; J=${sz#*:}
  for arm in $ARMS; do
    X=; P=0; L=; [ $arm = T ] && { X="--cli-extra --trace"; P=1; }
    case $arm in E*) L=$LEV_E;; Q*) L=$LEV_E,dit_qkvf;; esac
    say "$arm $S start levers ${L:-shipped} load $(cut -d' ' -f1-3 /proc/loadavg)"
    TT_BIO_LEVERS=$L SPLIT_OUT=$OUT/wcdiff.jsonl SPLIT_ARM=$arm-$S WCDIFF_PROBE=$P \
    PYTHONPATH=$TREE/perf/opendde_v2/wcdiff/site:$TREE timeout 5000 python $TREE/perf/mol1/fair/run.py --model opendde-v2 \
      --input $J --size $S --chips $CHIP --part dev --out $OUT/$arm-$S --rounds 1 --max-attempts 2 --firmware $fw \
      --checkpoint $CKPT --frozen-msa --arm wcdiff-$arm --work $WORK $X > $OUT/$arm-$S.log 2>&1
    say "$arm $S end rc=$?"
  done
done
say DONE
