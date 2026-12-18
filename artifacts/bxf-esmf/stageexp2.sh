set -u
# bxf-esmf: the SERVED-path version of stageexp. census.py --synced patches _denoise_step, which kills the
# diffusion ttnn trace, so its struct_draw growth is the EAGER diffusion, not what users run. census_coarse.py
# keeps the trace intact (and reports trace_stats, so the trace is verified to have fired). Free vs half-core
# per stage, two replicates, so the growth that survives tracing is the host work a width lever has to cover.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1; CORE=$2
exec >>"$W/stageexp2-c$CHIP.log" 2>&1
echo "=== stageexp2 chip $CHIP core $CORE start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/stageexp2"
for arm in free hog free2 hog2; do
  SPIN=""
  case "$arm" in hog*) taskset -c "$CORE" python -c "
while True: pass" & SPIN=$!; echo "--- spinner $SPIN";; esac
  echo "--- $arm $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    taskset -c "$CORE" timeout 2400 python perf/bxf_esmf/census_coarse.py --fast --warm 1 \
      --out "$W/stageexp2/$arm.json"
  echo "--- $arm rc=$? $(date -u +%FT%TZ)"
  [ -n "$SPIN" ] && kill "$SPIN" && echo "--- killed $SPIN"
done
echo "=== stageexp2 done $(date -u +%FT%TZ) ==="
