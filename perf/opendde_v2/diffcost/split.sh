#!/bin/bash
# Per-section diffusion cost at 512 on Blackhole (split.py), bf16 vs fp32 diffusion, one card, one window.
# Run on qb1/qb2 from a clone of this branch: split.sh OUT CARD [--new TREE] [--rounds R] [ARM...]
# ARM = A (BH normal + diffusion_bf16, the pre-fix precision) | B (the shipping BH normal set, fp32 diffusion)
# | N (shipping set on the clone TREE, for an A/B of two commits). Default "A B A B", 2 rounds per arm.
# --fold drops the split instrument (split_site): plain fold walls, for the full-fold A/B of two trees.
# Books CARD through the arbiter as fleet-opendde-v2-diffcost, holds the card flock only while it runs.
O=$(readlink -f ${1:?out}); C=${2:?card}; shift 2; TN=; R=2; SITE=split_site
while [ "${1:0:2}" = -- ]; do case $1 in --new) TN=$(readlink -f $2);; --rounds) R=$2;; --fold) SITE=; shift; continue;; esac; shift 2; done
ARMS=${*:-A B A B}
T=$(cd "$(dirname "$0")/../../.." && pwd); K=$HOME/conf/opendde-v2; PY=$K/ttbio-venv/bin/python
CK=$K/drop/opendde_v2_rc_bf16.pt; IN=$K/fair-tt/inputs; [ -d $IN ] || IN=$K/fairgpu/inputs/inputs
HARN=$HOME/.coworker/wt/opendde-v2-fair-tt/perf/mol1/fair/run.py
OWN=fleet-opendde-v2-diffcost; B="python3 $HOME/spd/feed/book.py"
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p $O; exec >> $O/arm.log 2>&1
. "$(dirname "$0")/cardok.sh"
echo "tree $(git -C $T rev-parse --short HEAD) new ${TN:+$(git -C $TN rev-parse --short HEAD)} card $C arms $ARMS rounds $R $(date -u +%FT%TZ)"
while :; do
  read s e < <($B add $OWN $C $((900 * $(echo $ARMS | wc -w))) --note "opendde-v2-diffcost 512 ${SITE:+split}${SITE:-fold A/B}")
  busy=0; $B active $C --except $OWN >/dev/null 2>&1 && busy=1
  [ $(date +%s) -ge $s ] && [ $busy = 0 ] && break
  sleep 60
done
L=$(cardlock $C)
exec 9> "$L"; flock -w 1800 9 || { echo "lock busy $L $(date -u +%FT%TZ)"; $B rm $OWN; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
LA=$(PYTHONPATH=$T $PY -c "from tt_bio.opendde import BH_NORMAL_LEVERS as L; print(','.join(sorted(L | {'diffusion_bf16'})))")
i=0
for arm in $ARMS; do
  i=$((i+1)); n=$arm$i
  TA=$T; case $arm in A) LV=$LA;; B) LV=;; N) LV=; TA=${TN:?arm N needs --new TREE};; esac
  echo "arm $n tree $(git -C $TA rev-parse --short HEAD) levers=${LV:-shipping} lock=$L $(date -u +%FT%TZ)"
  (cd $IN && env TT_BIO_LEVERS=$LV ${SITE:+SPLIT_OUT=$O/split.jsonl SPLIT_ARM=$n} PYTHONPATH=${SITE:+$TA/perf/opendde_v2/diffcost/$SITE:}$TA \
    TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN timeout 3600 \
    $PY $HARN --model opendde-v2 --input k512_9fm7.json --size 512 --chips $C --part dev --firmware "$fw" --rounds $R \
    --out $O/$n --frozen-msa --checkpoint $CK --arm normal \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > $O/$n.log 2>&1 9>&-)
  echo "rc $? $n $(date -u +%FT%TZ)"
done
$B rm $OWN
echo "SPLIT-DONE $(date -u +%FT%TZ)"
