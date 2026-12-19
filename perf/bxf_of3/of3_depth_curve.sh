#!/usr/bin/env bash
# bxf-of3 on .33: the MSA module's cost against MSA depth, on one target, at real served shapes.
# Depth is cut in the a3m (max_msa_seqs never reaches the of3 featuriser). DIAGNOSTIC: the shipped
# fold always uses the whole alignment, which is the reference's own inference rule.
# Usage: of3_depth_curve.sh <chip> <fast|normal> <rows> <target>
set -u
CHIP=$1 MODE=$2 ROWS=$3 TGT=$4
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/depthcurve; mkdir -p $O; L=$O/c$CHIP-$MODE.log
D=$O/data-$ROWS
if [ ! -d $D ]; then
  mkdir -p $D/msa; ln -sfn $B/spd-data/inputs $D/inputs
  ROWS=$ROWS python3 - "$B/spd-data/msa" "$D/msa" <<'PY'
import os, sys
from pathlib import Path
src, dst, keep = Path(sys.argv[1]), Path(sys.argv[2]), int(os.environ["ROWS"])
for f in src.glob("*.a3m"):
    out, seen = [], 0
    for ln in f.read_text().splitlines(True):
        if ln.startswith(">"):
            seen += 1
            if seen > keep: break
        out.append(ln)
    dst.joinpath(f.name).write_text("".join(out))
PY
fi
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE rows=$ROWS $TGT start load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
cd $T
timeout 1800 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $D $F --samples 1 \
  --inputs $TGT --out $O/$MODE-$TGT-$ROWS.json > $O/$MODE-$TGT-$ROWS.out 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end rows=$ROWS rc=$rc" >> $L
