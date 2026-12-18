set -u
# bxf-esmf: split one fold\x27s main-thread CPU into time INSIDE ttnn calls (dispatch, holds the GIL) and
# OUTSIDE them (torch / numpy / Python glue). Only the outside share is fillable by another fold\x27s dispatch,
# so this bounds the width ceiling the hostexp probe measured from above.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/opsplit-c$CHIP.log" 2>&1
echo "=== opsplit chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf   timeout 1800 python perf/spd_bhbisect/opstream.py "$W/opsplit-c$CHIP.json"     perf/bxf_esmf/probe_arm1.py --label opsplit --repeat 3 --out "$W/opsplit-arm-c$CHIP.json"
echo "=== opsplit rc=$? $(date -u +%FT%TZ) ==="
