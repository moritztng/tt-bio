set -u
# bxf-esmf: per-fold split of main-thread CPU into INSIDE ttnn (dispatch, holds the GIL, NOT fillable by a
# second fold) and OUTSIDE it (torch / numpy, releases the GIL, fillable). One process at --repeat 1 and one
# at --repeat 4; the difference over 3 folds is the per-fold split, with the build and the weight load
# cancelled out. This decides whether the measured 1.43 s of device idle is reachable by a width lever.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/opsplit2-c$CHIP.log" 2>&1
echo "=== opsplit2 chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
for n in 1 4 1 4; do
  echo "--- repeat $n $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf     timeout 1800 python perf/spd_bhbisect/opstream.py "$W/opsplit2-r$n-$RANDOM-c$CHIP.json"       perf/bxf_esmf/probe_arm1.py --label "r$n" --repeat $n --out "$W/opsplit2-arm-r$n-c$CHIP.json"
  echo "--- repeat $n rc=$? $(date -u +%FT%TZ)"
done
echo "=== opsplit2 chip $CHIP done $(date -u +%FT%TZ) ==="
