#!/usr/bin/env bash
# After the plain upstream capture: trunk-only upstream arms with bf16-rounded pairformer outputs (z, then s+z).
# Confined to qb2 cores 12-15, nice 19 (D-ko-33: timed TT folds share this host).
set -u
K=$HOME/conf/opendde-v2; C=$K/confshift
while kill -0 "${1:?wait pid}" 2>/dev/null; do sleep 30; done
cd $K/ref
for r in z sz; do
  OPENDDE_ROOT_DIR=$PWD/root taskset -c 12-15 nice -n 19 venv/bin/python -I $C/bin/up_capture.py \
    --job $K/fairgpu-q/inputs/quality/8c5h-assembly1.json --seed 42 --out $C/up_8c5h_s42_r$r --threads 4 \
    --round $r --step 2 --sample 1 > $C/up_8c5h_s42_r$r.log 2>&1
  echo "$(date -u +%FT%TZ) round=$r rc=$?"
done
