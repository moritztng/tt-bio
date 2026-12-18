set -u
# bxf-esmf: per-process re-screen of the eleven BH levers the brief named, armed BEFORE the build.
# The in-process screen (probe_arms.py) was blind to build-time levers; probe_arm1.py builds per arm.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1; shift
L=$W/rescreen2-c$CHIP.log
exec >>"$L" 2>&1
echo "=== rescreen2 chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
fuser /dev/tenstorrent/$CHIP 2>&1; tail -n 1 /mnt/tt-data/pod_lock/claim
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/rescreen2"
for spec in "$@"; do
  lab=${spec%%:*}; lev=${spec#*:}
  echo "--- $lab [$lev] $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 1800 python perf/bxf_esmf/probe_arm1.py --label "$lab" --levers "$lev" \
      --out "$W/rescreen2/$lab-c$CHIP.json"
  echo "--- $lab rc=$? $(date -u +%FT%TZ)"
done
echo "=== rescreen2 chip $CHIP done $(date -u +%FT%TZ) ==="
