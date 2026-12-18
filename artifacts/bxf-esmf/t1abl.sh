set -u
# bxf-esmf: price T1 (multicast trimul_in_t1, 628 calls/fold) in the fold. T2CM taught that a balanced kernel
# reads free under a one-sided ablation, so the arms are compute-all (527), movement-all (112), both (639),
# then the two matmul phases alone. Base first and last.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1; TAG=${2:-t1abl2}; shift 2 2>/dev/null || shift
ARMS="${*:-0 639 527 112 4 2 0}"
exec >>"$W/$TAG-c$CHIP.log" 2>&1
echo "=== $TAG chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/$TAG"
n=0
for arm in $ARMS; do
  n=$((n+1))
  echo "--- t1abl=$arm $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 1800 python perf/bxf_esmf/probe_arm1.py --t1abl "$arm" --repeat 4 \
      --label "t1abl$arm" --out "$W/$TAG/$n-a$arm.json"
  echo "--- t1abl=$arm rc=$? $(date -u +%FT%TZ)"
done
echo "=== $TAG done $(date -u +%FT%TZ) ==="
