#!/bin/bash
# First end-to-end Kestrel fold on one card through the OpenDDE serving path, with the
# public OpenDDE checkpoint on the same input as the control. AICLK of the card sampled
# every 2 s for the whole run. Outputs stay under ~/conf/kestrel (700).
# usage: perf/kestrel/e2e_smoke.sh <umd_card> <sysfs_node> <input.yaml> <out_dir>
set -u
CARD=$1; NODE=$2; INP=$3; OUT=$4
PY=${PY:-$HOME/tt-bio-dev/env/bin/python}
CKPT=${KESTREL_CKPT:-$HOME/conf/kestrel/drop/opendde_v2_rc_bf16.pt}
umask 077; mkdir -p "$OUT"
( while :; do echo "$(date -u +%s) $(cat "/sys/class/tenstorrent/tenstorrent!$NODE/tt_aiclk")"; sleep 2; done ) > "$OUT/aiclk.log" &
CLK=$!
trap 'kill $CLK' EXIT
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:kestrel-port
for arm in v1 kestrel; do
  if [ $arm = kestrel ]; then export OPENDDE_CKPT=$CKPT; else unset OPENDDE_CKPT; fi
  t0=$(date -u +%s)
  timeout 3600 "$PY" -m tt_bio.main predict "$INP" --model opendde --seed 0 --out_dir "$OUT/$arm" > "$OUT/$arm.log" 2>&1
  echo "$arm rc=$? start=$t0 end=$(date -u +%s)" >> "$OUT/runs.txt"
done
echo DONE >> "$OUT/runs.txt"
