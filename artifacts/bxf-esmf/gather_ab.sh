set -u
# bxf-esmf: A-B-B-A on the IL=16 bfp8 T1 gather. qb1 cannot give a quiet window (SPD gapboard folds there
# outside the benchlock), so this reads the DELTA on a .33 chip. The absolute cell stays qb1 p150a.
# A = shipping BH fast set minus the gather, B = branch HEAD. Note --levers=VALUE: a value starting with
# "-" must use the = form or argparse reads it as the next option.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1; shift
exec >>"$W/gather_ab-c$CHIP.log" 2>&1
echo "=== gather_ab chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/gather_ab"
for spec in "$@"; do
  lab=${spec%%:*}; lev=${spec#*:}
  echo "--- $lab [$lev] $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf     timeout 1800 python perf/bxf_esmf/probe_arm1.py --label "$lab" --levers="$lev" --repeat 5       --out "$W/gather_ab/$lab-c$CHIP.json"
  echo "--- $lab rc=$? $(date -u +%FT%TZ)"
done
echo "=== gather_ab chip $CHIP done $(date -u +%FT%TZ) ==="
