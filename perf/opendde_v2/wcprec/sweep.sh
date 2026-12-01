#!/bin/bash
# Sweep every copied golden through prec_emu.py, one json each.
cd ~/conf/opendde-v2/wcprec
mkdir -p out
for g in goldens/*.pt; do
  b=$(basename $g __call0.pt)
  [ -s out/$b.json ] && continue
  case $b in DiffusionModule__*) continue;; esac
  OMP_NUM_THREADS=8 nice -n 10 ./venv/bin/python -I prec_emu.py --golden $g --out out/$b.json > out/$b.log 2>&1
done
echo SWEEPDONE
