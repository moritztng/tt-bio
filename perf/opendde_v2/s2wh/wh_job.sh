#!/bin/bash
# OpenDDE-v2-WC stack S2 on one lent Wormhole chip (pool.sh sets CHIP, holds its flock): warm fold ABBA, S2 vs conf/opendde-v2,
# at 512, 256 and 1024 (in that order, so a short lend still reads 512), plus K arms at 512 (S2 without dit_kc) to price
# dit_kc inside the stack. Through the fair harness: AICLK sampled in-fold, coords sha per round.
#   B  $TD/tree-base (conf/opendde-v2)     S  $TD/tree-s2 (wk/opendde-v2-wc-stack-2), served set
#   K  $TD/tree-s2 with TT_BIO_LEVERS = its WH normal minus dit_kc
# usage: wh_job.sh OUT   env: K (kit), TD (trees dir), ROUNDS (warm rounds per arm, default 1)
set -u
OUT=$1; TD=${TD:-$HOME/conf/opendde-v2/wc-s2wh}
KIT=${K:-$HOME/conf/opendde-v2/fair-tt/gate}; CKPT=$KIT/opendde_v2_rc_bf16.pt; INP=${INP:-$KIT/inputs}; ROUNDS=${ROUNDS:-1}
WORK=recycling_steps=10,sampling_steps=200,diffusion_samples=5
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-opendde-v2-wc-s2wh} TT_BIO_OPENDDE_V2_CONFORMERS=$KIT/ccd_table.npz
fw=$(cat $KIT/fw 2>/dev/null || echo unknown)
LEV_K=$(cd /tmp && PYTHONPATH=$TD/tree-s2 python -c "import tt_bio.opendde as O; print(','.join(sorted(O.NORMAL_LEVERS - {'dit_kc'})))" | tail -1)
case $LEV_K in *dit_shoist*) ;; *) say "bad K set: $LEV_K"; exit 4;; esac
say "start $(hostname) chip $CHIP rounds $ROUNDS"
cd $INP || exit 3
in_for(){ case $1 in 256) echo k256_5sak.json;; 512) echo k512_9fm7.json;; 1024) echo k1024_7wux.json;; esac; }
# size:arm:tree:levers ("" = the tree's own served set)
for spec in 512:B1:base: 512:S1:s2: 512:K1:s2:K 512:K2:s2:K 512:S2:s2: 512:B2:base: \
            256:B1:base: 256:S1:s2: 256:S2:s2: 256:B2:base: \
            1024:B1:base: 1024:S1:s2: 1024:S2:s2: 1024:B2:base:; do
  IFS=: read -r size arm tree lv <<< "$spec"; T=$TD/tree-$tree; L=""; [ "$lv" = K ] && L=$LEV_K
  [ -d $T ] || { say "$size $arm missing tree $T"; continue; }
  say "$size $arm start tree $tree levers ${lv:-served} load $(cut -d' ' -f1-3 /proc/loadavg)"
  ( [ -n "$L" ] && export TT_BIO_LEVERS=$L
    PYTHONPATH=$T timeout 5400 python $T/perf/mol1/fair/run.py --model opendde-v2 --input $(in_for $size) --size $size \
      --chips $CHIP --part dev --out $OUT/$arm-$size --rounds $ROUNDS --max-attempts 2 --firmware $fw --checkpoint $CKPT \
      --frozen-msa --arm wcs2wh-$arm-$size --work $WORK > $OUT/$arm-$size.log 2>&1 )
  say "$size $arm end rc=$?"
done
say DONE
