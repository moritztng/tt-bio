set -u
# bxf-esmf: how much of ESMFold2's host time is EXPOSED (= how much the device sits idle), which is the
# ceiling for any width/interleave lever. Both arms pin the fold to ONE core with OMP=1, so only host CPU
# availability differs: arm `free` has the core to itself, arm `half` shares it with one spinner, which
# halves every host cycle the fold gets. Wall unchanged => host is hidden behind the device and width buys
# nothing; wall up by the host share => the device is idle that long and width has room.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1; CORE=$2; shift 2
exec >>"$W/hostexp-c$CHIP.log" 2>&1
echo "=== hostexp chip $CHIP core $CORE start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/hostexp"
for spec in "$@"; do
  lab=${spec%%:*}; hog=${spec#*:}
  SPIN=""
  if [ "$hog" = "hog" ]; then
    taskset -c "$CORE" python -c "
while True: pass" &
    SPIN=$!
    echo "--- spinner pid $SPIN on core $CORE"
  fi
  echo "--- $lab [$hog] $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    taskset -c "$CORE" timeout 2400 python perf/bxf_esmf/probe_arm1.py --label "$lab" --repeat 3 \
      --out "$W/hostexp/$lab-c$CHIP.json"
  echo "--- $lab rc=$? $(date -u +%FT%TZ)"
  if [ -n "$SPIN" ]; then kill "$SPIN"; echo "--- killed spinner $SPIN"; fi
done
echo "=== hostexp chip $CHIP done $(date -u +%FT%TZ) ==="
