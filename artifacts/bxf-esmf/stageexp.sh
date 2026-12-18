set -u
# bxf-esmf: WHERE the device-idle host time sits. Two synced per-stage censuses pinned to one core: one with
# the core to itself, one sharing it with a spinner (half the host cycles). The stage that grows carries the
# host work, which is what a width/prep-ahead lever has to cover.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1; CORE=$2
exec >>"$W/stageexp-c$CHIP.log" 2>&1
echo "=== stageexp chip $CHIP core $CORE start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/stageexp"
for arm in free hog free2 hog2; do
  SPIN=""
  case "$arm" in hog*) taskset -c "$CORE" python -c "
while True: pass" & SPIN=$!; echo "--- spinner $SPIN";; esac
  echo "--- $arm $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf     taskset -c "$CORE" timeout 2400 python perf/bxf_esmf/census.py --fast --warm 1 --synced 2       --out "$W/stageexp/$arm.json"
  echo "--- $arm rc=$? $(date -u +%FT%TZ)"
  [ -n "$SPIN" ] && kill "$SPIN" && echo "--- killed $SPIN"
done
echo "=== stageexp done $(date -u +%FT%TZ) ==="
