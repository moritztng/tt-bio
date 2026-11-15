#!/bin/bash
# opendde-v2-quality D-ko-283: queue the 67 WH-only regrade slices (whF, tree-whF-89eafad0e) once whregress p3 confirms
# the fix: 5-sample mean 7zj4 ipTM on p3/fix >= 0.60 (p1: good tree 0.684, broken d439 0.356). Else HOLD, queue nothing.
Q=~/conf/opendde-v2/quality; P=~/conf/opendde-v2/whregress/p3; L=$Q/whF_fire.log
for i in $(seq 1 180); do
  if grep -q "fix 7zj4-assembly1 rc=" $P/runs.log 2>/dev/null; then
    m=$(python3 -c "
import json,glob
fs=sorted(glob.glob(\"$P/fix/**/7zj4-assembly1_summary_confidence_sample_*.json\",recursive=True))
ip=[json.load(open(f))[\"iptm\"] for f in fs]; print(len(ip), sum(ip)/len(ip) if ip else 0)")
    set -- $m; echo "$(date -u +%FT%TZ) p3 fix 7zj4 n=$1 mean_iptm=$2 ($(grep "fix 7zj4" $P/runs.log))" >> $L
    if [ "$1" = 5 ] && python3 -c "import sys; sys.exit(0 if $2 >= 0.60 else 1)"; then
      mv $Q/whF/2-opendde-v2-quality-whF-*.sh ~/spd/pool/queue/ && echo "$(date -u +%FT%TZ) WHF-FIRED 67 slices queued" >> $L
    else echo "$(date -u +%FT%TZ) WHF-HOLD fix not confirmed, nothing queued" >> $L; fi
    exit 0
  fi
  sleep 60
done
echo "$(date -u +%FT%TZ) WHF-TIMEOUT no p3 7zj4 fix result in 3 h" >> $L
