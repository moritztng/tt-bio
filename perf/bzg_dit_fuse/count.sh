#!/bin/bash
# Count the device programs of one diffusion step on a Galaxy .33 chip, for one lever set (row bzg-dit-fuse).
# Not a timing leg: it takes no timing lock and runs at any loadavg, on a chip no leg is using.
#
#   CHIP=17 SPEC= nohup bash perf/bzg_dit_fuse/count.sh > out/count_base.log 2>&1 &     # today's default
#   CHIP=17 SPEC=dit_gres,dit_shard,dit_fc123g,atom_mod bash perf/bzg_dit_fuse/count.sh  # the stack
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dit-fuse}; T=$ROW/tt-bio
PY=${PY:-/home/ttuser/bzg/env/bin/python}
CHIP=${CHIP:?CHIP=<chip>}; SPEC=${SPEC-}
TAG=${TAG:-$([ -n "$SPEC" ] && echo "$SPEC" | tr ',' '_' || echo base)}
OUT=$ROW/out; mkdir -p "$OUT"
cd "$T" || exit 1
. perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
why=$(foreign) && { echo "NOT LAUNCHING: $why"; exit 3; }

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { echo "chip $CHIP busy 2 h"; exit 4; }
taskset -c $CHIP,$((CHIP + 32)) env \
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-dit-fuse \
  TT_METAL_CACHE=$ROW/mcache/c$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
  timeout ${TIMEOUT_S:-3600} "$PY" perf/bzx_diffusion/opcount.py --tree "$T" --size 512 --target cfcb \
    --steps 4 ${SPEC:+--add-levers "$SPEC"} --out "$OUT/opcount_$TAG.json"
echo "$(date -u +%FT%TZ) opcount $TAG rc=$?"
