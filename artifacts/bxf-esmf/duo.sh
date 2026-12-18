set -u
# bxf-esmf: screen the two-fold interleave (see perf/bxf_esmf/duofold.py). Two instances, one chip,
# seq vs par arms interleaved so drift cannot pay for the result.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/duo-c$CHIP.log" 2>&1
echo "=== duo chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/duo"
TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
  timeout 3600 python perf/bxf_esmf/duofold.py --fast --reps 2 --out "$W/duo/c$CHIP.json"
echo "=== duo rc=$? $(date -u +%FT%TZ) ==="
