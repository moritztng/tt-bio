#!/bin/bash
# Card-free e2e arms, run after the fp32 reference; two at a time. CONFIDENTIAL.
cd ~/conf/opendde-v2/wcprec
while pgrep -f "e2e_emu.py --arm fp32= --seed 0" >/dev/null; do sleep 30; done
D='^diffusion_module@fp32:fp32:HiFi4'
N="$D;transition@bfp8:bf16:HiFi2;tri_mul@bfp8:bf16:HiFi3;.@bf16:bf16:HiFi3"
run() { [ -s out/e2e/$1_s$2.pt ] || OMP_NUM_THREADS=5 nice -n 5 ./venv/bin/python -I e2e_emu.py --arm "$1=$3" --seed $2 --out out/e2e/$1_s$2.pt > out/e2e/$1_s$2.log 2>&1; }
run fp32 1 "" & run normal 0 "$N"; wait
run zb8 0 "$D;transition@bfp8:bf16:HiFi2;tri_(mul|att)@bfp8:bfp8:HiFi2;.@bf16:bf16:HiFi3" & run hifi2 0 "$D;transition@bfp8:bf16:HiFi2;.@bfp8:bf16:HiFi2"; wait
run normal 1 "$N" & run w4tr 0 "$D;transition@bfp4:bf16:HiFi2;tri_mul@bfp8:bf16:HiFi3;.@bf16:bf16:HiFi3"; wait
echo QUEUEDONE
