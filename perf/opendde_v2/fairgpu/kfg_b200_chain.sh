#!/bin/bash
# opendde-v2-fair-gpu B200 session chain (orchestrator note 2026-11-11 19:01Z). 1x secure B200 first (9 h cap, ~$107);
# if no 1x offer comes up on ssh, a 4x secure machine on GPU 0 only, cap 2.5 h so the spend stays ~$106.
# Every failed rental is destroyed the same minute by kfg_session.sh with a GPU-CUSTODY line.
cd "$(dirname "$0")"; export QB2=qb2:conf/opendde-v2/fairgpu VAST_FLOOR_USD=5
bash kfg_session.sh kfg-b200-1 9
grep -q no-offer results/kfg-b200-1/SESSION-END 2>/dev/null || exit 0
BOXENV="CUDA_VISIBLE_DEVICES=0" bash kfg_session.sh kfg-b200-4x 2.5 \
  'gpu_name=B200 num_gpus=4 cuda_max_good>=13.2 inet_down>=200 reliability>=0.90 dph<=46 disk_space>=200'
