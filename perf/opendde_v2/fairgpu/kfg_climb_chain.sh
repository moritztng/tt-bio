#!/bin/bash
# opendde-v2-fair-gpu batch climb (PROTOCOL s4) on one B200 box, after the K=1 timing session kfg-b200-r1-2x.
# PHASES=climb re-measures the two passing bf16 arms at K=1 on the same box, then doubles K per gated size until a
# rung fails or two rungs each buy < 2 %. Tries the 1x host first (cheapest), then 2x (GPU 0 timed), every 15 min
# until one session runs or ROUNDS run out. While the quality tier-B boxes still bill, the floor keeps $45 for them.
cd "$(dirname "$0")"; export QB2=qb2:conf/opendde-v2/fairgpu SSH_WAIT=600 BOOT_WAIT=1200
Q='cuda_max_good>=13.2 inet_down>=200 reliability>=0.90 disk_space>=200 gpu_name=B200'
ARMS=bf16-cueq-fastln,bf16-cueq
for r in $(seq ${ROUNDS:-96}); do
  pgrep -f 'kfg_session.sh kfg-quality' >/dev/null && export VAST_FLOOR_USD=45 || export VAST_FLOOR_USD=5
  for leg in "1 5 num_gpus=1 dph<=13" "2x 5 num_gpus=2 dph<=24"; do
    set -- $leg; L=kfg-b200-climb$r-$1
    BOXENV="PHASES=climb ARMS=$ARMS SIZES=k256_5sak,k512_9fm7,k1024_7wux CUDA_VISIBLE_DEVICES=0" bash kfg_session.sh $L $2 "$Q $3 $4"
    [ -f results/$L/SESSION-END ] && ! grep -q no-offer results/$L/SESSION-END && { echo "$L" > results/B200-CLIMB; exit 0; }
    [ -d results/$L ] && [ ! -f results/$L/instance ] && rm -rf results/$L   # refused before renting: keep results/ readable
  done
  echo "$(date -u +%FT%TZ) climb round $r rented nothing, next try in 15 min"; sleep 900
done
echo "$(date -u +%FT%TZ) CLIMB-CHAIN-END no B200 after ${ROUNDS:-96} rounds"
