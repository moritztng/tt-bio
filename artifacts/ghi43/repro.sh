#!/bin/bash
cd "$(dirname "$0")"; WT=$(cd ../..; pwd)
for i in $(seq 1 ${N:-10}); do
  ( sleep 8; ~/.local/bin/tt-smi -s 2>/dev/null | python3 -c "import json,sys;print(json.load(sys.stdin)[\"device_info\"][0][\"telemetry\"][\"aiclk\"])" > clk.$i ) &
  t0=$(date +%s); cd $WT
  TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:ghi-ttbio-43 PYTHONPATH=$WT $EXTRA timeout -s INT 240 /home/ttuser/tt-bio-dev/env/bin/python3 -m tt_bio.main predict artifacts/ghi43/screen --model esmfold2-fast --out_dir artifacts/ghi43/out --override --devices 0 > artifacts/ghi43/run.$i.log 2>&1
  rc=$?; cd - >/dev/null; wait
  echo "run $i rc=$rc secs=$(( $(date +%s)-t0 )) clk=$(cat clk.$i)" | tee -a results.txt
  sleep 3
done
echo FINISHED >> results.txt
