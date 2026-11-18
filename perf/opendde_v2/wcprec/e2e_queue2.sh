#!/bin/bash
# Card-free e2e arms for the bfp8 pair-activation lever (orchestrator D-wc-07), beside e2e_queue.sh. CONFIDENTIAL.
cd ~/conf/opendde-v2/wcprec
while pgrep -f "e2e_emu.py --arm fp32= --seed 0" >/dev/null; do sleep 30; done
N='^diffusion_module@fp32:fp32:HiFi4;transition@bfp8:bf16:HiFi2;tri_mul@bfp8:bf16:HiFi3;.@bf16:bf16:HiFi3'
Z='STORE:^(?!diffusion_module).*(^|\.)blocks\.\d+$@bfp8'
U='STORE:^(?!diffusion_module).*\.(tri_mul_(in|out)|tri_att_(start|end)|pair_transition)$@bfp8'
run() { [ -s out/e2e/$1_s$2.pt ] || OMP_NUM_THREADS=3 nice -n 5 ./venv/bin/python -I e2e_emu.py --arm "$1=$3" --seed $2 --out out/e2e/$1_s$2.pt > out/e2e/$1_s$2.log 2>&1; }
run z8 0 "$Z;$N" & run pair8 0 "$Z;$U;AB@bfp8;$N"; wait
echo QUEUE2DONE
