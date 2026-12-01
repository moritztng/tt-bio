#!/bin/bash
# Diffusion-loop census on one qb2 Blackhole card (the p150a stand-in, PROTOCOL D-ko-19): the shipped BH normal fold
# (trace on, edm_device rollout) with probe.py, 512 then 256, 1 cold + 1 warm each. Books CARD through the arbiter as
# fleet-opendde-v2-wc-diffusion and holds the card flock only while it runs.   usage: bh_job.sh OUT CARD
O=$(readlink -f ${1:?out}); C=${2:?card}
T=$(cd "$(dirname "$0")/../../.." && pwd); K=$HOME/conf/opendde-v2; PY=$K/ttbio-venv/bin/python
CK=$K/drop/opendde_v2_rc_bf16.pt; IN=$K/fair-tt/inputs; [ -d $IN ] || IN=$K/fairgpu/inputs/inputs
OWN=fleet-opendde-v2-wc-diffusion; B="python3 $HOME/spd/feed/book.py"
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz WCDIFF_VARIANTS=${WCDIFF_VARIANTS:-"dit_mask_bf16:+"}
mkdir -p $O; exec >> $O/arm.log 2>&1
. "$T/perf/opendde_v2/diffcost/cardok.sh"
echo "tree $(git -C $T rev-parse --short HEAD) card $C $(date -u +%FT%TZ)"
while :; do
  read s e < <($B add $OWN $C 3000 --note "opendde-v2-wc-diffusion diffusion census 512+256")
  busy=0; $B active $C --except $OWN >/dev/null 2>&1 && busy=1
  [ $(date +%s) -ge $s ] && [ $busy = 0 ] && break
  sleep 60
done
L=$(cardlock $C)
exec 9> "$L"; flock -w 1800 9 || { echo "lock busy $L $(date -u +%FT%TZ)"; $B rm $OWN; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
for sz in 512:k512_9fm7.json 256:k256_5sak.json; do
  S=${sz%%:*}; J=${sz#*:}
  echo "P-$S start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
  (cd $IN && env SPLIT_OUT=$O/wcdiff.jsonl SPLIT_ARM=P-$S PYTHONPATH=$T/perf/opendde_v2/wcdiff/site:$T \
    TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN timeout 3000 \
    $PY $T/perf/mol1/fair/run.py --model opendde-v2 --input $J --size $S --chips $C --part p300c --firmware "$fw" --rounds 1 \
    --out $O/P-$S --frozen-msa --checkpoint $CK --arm wcdiff \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > $O/P-$S.log 2>&1 9>&-)
  echo "rc $? P-$S $(date -u +%FT%TZ)"
done
$B rm $OWN
