#!/bin/bash
# Recentre levers A/B on one qb2 Blackhole card (the p150a stand-in). First rec_check.py (kernel vs composition, bit
# compare, float64 error, ms a call). Then 512 arm P = the shipped BH normal fold with probe.py (sections, then
# WCDIFF_VARIANTS toggled in-process with a step-output bit compare), then E / R / K interleaved (E = the shipped set
# named explicitly, R = E + dit_rec_at, K = E + dit_rec_k), probe off, coords digest per fold; 256 E / K. Books CARD
# through the arbiter as fleet-opendde-v2-wc-diffusion and holds the card flock only while it runs.
# usage: bh_ab.sh OUT CARD LEVERS(comma list = the shipped set the census recorded)
O=$(readlink -f ${1:?out}); C=${2:?card}; LEV_E=${3:?levers}
T=$(cd "$(dirname "$0")/../../.." && pwd); K=$HOME/conf/opendde-v2; PY=$K/ttbio-venv/bin/python
CK=$K/drop/opendde_v2_rc_bf16.pt; IN=$K/fair-tt/inputs; [ -d $IN ] || IN=$K/fairgpu/inputs/inputs
OWN=fleet-opendde-v2-wc-diffusion; B="python3 $HOME/spd/feed/book.py"
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz WCDIFF_VARIANTS=${WCDIFF_VARIANTS:-"dit_rec_at:+ dit_rec_k:+"}
mkdir -p $O; exec >> $O/arm.log 2>&1
. "$T/perf/opendde-v2/diffcost/cardok.sh"
echo "tree $(git -C $T rev-parse --short HEAD) card $C $(date -u +%FT%TZ)"
while :; do
  read s e < <($B add $OWN $C 4200 --note "opendde-v2-wc-diffusion recentre A/B 512+256")
  busy=0; $B active $C --except $OWN >/dev/null 2>&1 && busy=1
  [ $(date +%s) -ge $s ] && [ $busy = 0 ] && break
  sleep 60
done
L=$(cardlock $C)
exec 9> "$L"; flock -w 1800 9 || { echo "lock busy $L $(date -u +%FT%TZ)"; $B rm $OWN; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "rec_check start $(date -u +%FT%TZ)"
env PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN timeout 900 \
  $PY $T/perf/opendde-v2/wcdiff/rec_check.py $O/rec_check.jsonl > $O/rec_check.log 2>&1 9>&-
echo "rc $? rec_check $(date -u +%FT%TZ)"
for run in 512:P 512:E 512:K 512:R 512:E2 512:K2 256:E 256:K; do
  S=${run%%:*}; A=${run#*:}; J=k512_9fm7.json; [ $S = 256 ] && J=k256_5sak.json
  P=0; [ $A = P ] && P=1
  LV=$LEV_E; case $A in R*) LV=$LEV_E,dit_rec_at;; K*) LV=$LEV_E,dit_rec_k;; esac
  echo "$A-$S start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
  (cd $IN && env SPLIT_OUT=$O/wcdiff.jsonl SPLIT_ARM=$A-$S WCDIFF_PROBE=$P TT_BIO_LEVERS=$LV \
    PYTHONPATH=$T/perf/opendde-v2/wcdiff/site:$T \
    TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN timeout 3000 \
    $PY $T/perf/mol1/fair/run.py --model opendde-v2 --input $J --size $S --chips $C --part p300c --firmware "$fw" --rounds 1 \
    --out $O/$A-$S --frozen-msa --checkpoint $CK --arm wcdiff-$A \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > $O/$A-$S.log 2>&1 9>&-)
  echo "rc $? $A-$S $(date -u +%FT%TZ)"
done
$B rm $OWN
echo DONE
