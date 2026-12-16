#!/bin/bash
# bzg-stack-grade: 44-fold normal gate, one tree per arm (n0 = main cabbcd14b0, kc = + kl-contract 44f828c78c)
set -u
R=/home/ttuser/bzg/bzg-stack-grade
RUN=${RUN:-$R/run1}
G=$R/base/perf/bzg_precision/grade_glx.sh
mkdir -p $RUN
export ROW=$R DATA=$R/spd-data RUN XCHECK=0
TREE=$R/base CHIPS=26 ARMS=n0 setsid nohup bash $G > $RUN/n0.log 2>&1 &
echo "n0 pid $!"
TREE=$R/kc CHIPS=27 ARMS=kc setsid nohup bash $G > $RUN/kc.log 2>&1 &
echo "kc pid $!"
sleep 20
setsid nohup bash $R/base/perf/bzg_precision/pod_watch.sh >> $RUN/watch.log 2>&1 &
echo "watch pid $!"
