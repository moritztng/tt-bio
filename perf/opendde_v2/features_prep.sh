#!/bin/bash
# preprocess_commands parity (row opendde-v2-features): upstream `opendde msa` vs `tt-bio prep` on the same job JSON.
# Both search the ColabFold MMseqs2 service; the test compares the updated JSONs (modulo the MSA paths) and the a3m
# files they name. Runs on qb2 at nice 19, cores 12-15, in ~/conf/opendde-v2/work/features/prep with ./tree = tt_bio of
# the sha under test. usage: [PREP_ARGS=--use_envdb] features_prep.sh JOB.json [...]   (log: prep.log, marker PREP-EXIT rc)
set -u; cd ~/conf/opendde-v2/work/features/prep; K=~/conf/opendde-v2
export OPENDDE_ROOT_DIR=$K/ref/root
rc=0
for j in "$@"; do n=$(basename "$j" .json); rm -rf up/$n tt/$n; mkdir -p up/$n tt/$n; cp "$j" up/$n/$n.json; cp "$j" tt/$n/$n.json
  echo "$(date -u +%FT%TZ) up $n"
  (cd up/$n && timeout 1800 taskset -c 12-15 nice -n 19 $K/ref/venv/bin/opendde msa -i $n.json -o msa > msa.log 2>&1) || { echo "UP-FAIL $n"; rc=1; }
  echo "$(date -u +%FT%TZ) tt $n"
  (cd tt/$n && PYTHONPATH=~/conf/opendde-v2/work/features/prep/tree timeout 1800 taskset -c 12-15 nice -n 19 \
     $K/ttbio-venv/bin/python -c 'from tt_bio.main import cli; cli()' prep $n.json --out_dir msa ${PREP_ARGS:-} > msa.log 2>&1) || { echo "TT-FAIL $n"; rc=1; }
done
echo "$(date -u +%FT%TZ) PREP-EXIT $rc"
