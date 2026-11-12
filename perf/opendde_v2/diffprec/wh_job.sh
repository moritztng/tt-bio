# opendde-v2-diffprec WH lever A/B arm, a ~/spd/pool job (pool.sh sets $CHIP). Generated per arm by wh_queue.sh, which
# fills ARM, DROP (names taken off the WH normal set, or "ALL" for no levers), CASE, SEED and TREE. A HOSTDIT word in
# DROP runs the token DiT on the host in fp32 (a probe copy of the tree with device_dit flipped; the engine is untouched).
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
K=/home/ubuntu/conf/opendde-v2; Q=$K/quality; D=$K/diffprec; O=$D/ab1/$ARM
export PATH=$Q/bin:$PATH
umask 077; mkdir -p $O; echo "$TREE" > $O/code_sha
( while :; do echo "$(date -u +%FT%TZ) $(cat /sys/class/tenstorrent/tenstorrent!$CHIP/tt_aiclk 2>/dev/null)"; sleep 1; done ) >> $O/aiclk-c$CHIP.log &
CLK=$!; trap "kill $CLK" EXIT
T=$D/tree-$TREE
case " $DROP " in *" HOSTDIT "*)
  DROP=$(echo $DROP | tr ' ' '\n' | grep -vx HOSTDIT | tr '\n' ' '); DROP=${DROP% }
  rm -rf $O/tree; cp -r $T $O/tree; T=$O/tree
  sed -i 's/^        self.device_dit = True$/        self.device_dit = False/' $T/tt_bio/protenix.py
  grep -q '^        self.device_dit = False$' $T/tt_bio/protenix.py || { echo "HOSTDIT patch failed" >> $O/arm.log; exit 2; };;
esac
if [ "$DROP" = ALL ]; then LEV=none; else
  LEV=$(cd /tmp && PYTHONPATH=$T python -c "import sys, tt_bio.opendde as o; print(','.join(sorted(o.NORMAL_LEVERS - set(sys.argv[1:]))))" $DROP | tail -1)
fi
echo "$(date -u +%FT%TZ) chip=$CHIP arm=$ARM levers=$LEV" >> $O/arm.log
d=$O/.runs/$CASE/seed_$SEED; mkdir -p $d
(cd $Q/inputsB && PYTHONPATH=$T TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEVERS=$LEV TT_BIO_LEASE_HOLDER=worker:opendde-v2-diffprec \
  TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair-tt/ccd_table.npz timeout 5400 python -m tt_bio.main predict $CASE.json --model opendde-v2 \
  --checkpoint $K/fair-tt/opendde_v2_rc_bf16.pt --diffusion_samples 5 --seed $SEED --out_dir $O) < /dev/null > $d/log 2>&1
echo "rc=$?" > $d/rc; echo "$(date -u +%FT%TZ) TT-DONE chip=$CHIP $ARM $CASE $SEED $(cat $d/rc)" >> $O/arm.log
