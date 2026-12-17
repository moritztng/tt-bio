#!/bin/bash
# Default-lever digest check for the S5 split: the leak fix + the gated atom_mod commit must fold
# cdk2x2_512 bit-identically to main with atom_mod off (its default), and fold 2 of one process must
# match fold 1 now that every per-fold memo is dropped between folds.
WT=/home/ttuser/.coworker/wt/bzx-s5-rebase
REF=/home/ttuser/bzx-s5-mainref
OUT=$WT/perf/bzx_diffusion/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-s5-rebase
unset TT_BIO_LEVERS
for leg in ours:$WT main:$REF; do
  name=${leg%%:*}; tree=${leg#*:}
  echo "=== $name ($tree) $(date -u +%FT%TZ)"
  PYTHONPATH="$tree" timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$tree"     --size 512 --target cdk2x2 --trace --repeat 2 --label s5_digest_$name     --out "$OUT/s5_digest_$name/ab.json"
  echo "$name rc=$?"
done
$PY - <<'PY'
import json
for n in ('ours','main'):
    d=json.load(open(f'/home/ttuser/.coworker/wt/bzx-s5-rebase/perf/bzx_diffusion/out/s5_digest_{n}/ab.json'))
    print(n, [f['cif_sha256'] for f in [d['cold']]+d['folds']])
PY
date -u +%FT%TZ > $OUT/s5_digest.done
