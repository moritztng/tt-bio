#!/bin/bash
# Row D2 A/Bs on the TRACED path (--trace, what the CLI serves on Blackhole), card 2, benchlocked.
#   run_fuse.sh SPEC[;SPEC...]   each SPEC a comma list A/B'd as one stack against the S1+S4 default
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-fuse
cd "$WT"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-fuse
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
IFS=';' read -ra SPECS <<< "$1"
for SPEC in "${SPECS[@]}"; do
  TAG=tr_$(echo "$SPEC" | tr "," "_")
  echo "=== A/B $SPEC (diffusion trace ON both arms) $(date -u +%FT%TZ) ==="
  $BL bzx-diffusion-fuse -- $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 4 --label "$TAG" \
    --out "perf/bzx_diffusion/out/$TAG/ab.json"  # own dir: the harness copies each fold CIF beside it by tag
  echo "rc=$? spec=$SPEC $(date -u +%FT%TZ)"
done
