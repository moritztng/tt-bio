#!/bin/bash
# opendde-v2-fair-gpu B200 timing chain (orchestrator D-ko-42, 2026-11-11 20:24Z). The only secure-cloud B200 host is
# 447869; it reached running and then never took the key inside 5 min three times, but served once. Each round tries
# its offers widest-budget-first: 2x (GPU 0 timed, cap 3 h), 4x (GPU 0, 2.5 h), 1x (4 h), with a 20 min boot and
# 10 min ssh window. A round that rents nothing sleeps an hour and tries again, with fresh labels so the same host
# offers are retried; offers that failed qualification stay out through vast-bad-offers. Stops at the first session
# that ran, or after ROUNDS rounds. PHASES=timing: references and the seed floor already exist (A100, D-ko-09).
# VAST_FLOOR_USD=60 keeps the five quality boxes (~$9/h, ~6 h left at 20:30Z) funded whatever this chain rents.
cd "$(dirname "$0")"; export QB2=qb2:conf/opendde-v2/fairgpu VAST_FLOOR_USD=${VAST_FLOOR_USD:-60} SSH_WAIT=600 BOOT_WAIT=1200
Q='cuda_max_good>=13.2 inet_down>=200 reliability>=0.90 disk_space>=200 gpu_name=B200'
for r in $(seq ${ROUNDS:-8}); do
  for leg in "2x 3 num_gpus=2 dph<=24" "4x 2.5 num_gpus=4 dph<=46" "1 4 num_gpus=1 dph<=13"; do
    set -- $leg; L=kfg-b200-r$r-$1
    BOXENV="PHASES=timing CUDA_VISIBLE_DEVICES=0" bash kfg_session.sh $L $2 "$Q $3 $4"
    [ -f results/$L/SESSION-END ] && ! grep -q no-offer results/$L/SESSION-END && { echo "$L" > results/B200-SESSION; exit 0; }
  done
  echo "$(date -u +%FT%TZ) round $r rented nothing, next try in 60 min"; sleep 3600
done
echo "$(date -u +%FT%TZ) CHAIN-END no B200 after ${ROUNDS:-8} rounds"
