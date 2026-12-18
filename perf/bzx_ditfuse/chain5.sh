#!/bin/bash
# Untimed bit-exact + no-OOM smokes for the default-on stack: ragged 507, 1536, 1568 normal, 512 --fast.
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
OUTD="$WT/perf/bzx_ditfuse/out/smoke_default"
mkdir -p "$OUTD"
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-dit-fuse
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
L=dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1
echo "=== chain5 start $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) ==="
for spec in "507:" "1536:" "1568:" "512:--fast"; do
  S=${spec%%:*}; F=${spec#*:}
  tag="smoke_s${S}${F:+_fast}"
  timeout 1200 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size "$S" $F \
    --target cdk2x2 --trace --ab-lever "$L" --repeat 1 --label "$tag" --out "$OUTD/$tag.json"
  echo "rc=$? $tag $(date -u +%FT%TZ)"
done
date -u +%FT%TZ > "$OUTD/DONE"
echo "=== chain5 ALL DONE $(date -u +%FT%TZ) ==="
