#!/bin/bash
# Row D2 P3 graded where it will actually run: on TOP of P1+P2, not on the unfused baseline.
# TT_BIO_LEVERS="+..." edits the model's own graded set (tenstorrent.model_levers), so BOTH arms build and fold
# with dit_gres+dit_shard+dit_fc123g on and --ab-lever toggles atom_mod alone. The stacked A/B (tr_p123) cannot
# separate P3: its -0.208 s is the whole stack, and a cross-run read against tr8 is void because that run was
# co-tenanted (its off arm sat 0.34 s above this one's).
WT=/home/ttuser/.coworker/wt/bzx-diffusion-fuse
cd "$WT" || exit 1
OUT=perf/bzx_diffusion/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-fuse
export TT_BIO_LEVERS="+dit_gres,dit_shard,dit_fc123g"
echo "P3 marginal queued $(date -u +%FT%TZ), base levers $TT_BIO_LEVERS"
BENCHLOCK_WAIT_S=14400 $BL bzx-diffusion-fuse -- timeout 3000 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" \
  --size 512 --target cdk2x2 --trace --ab-lever atom_mod --repeat 8 --label tr_p3m \
  --out "$OUT/tr_p3m/ab.json"
echo "P3 marginal rc=$? $(date -u +%FT%TZ)"
