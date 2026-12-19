set -u
# bxf-gpustudy: in-fold upper bound for idea E1 (compute the out-gate in the tail's epilogue instead of
# carrying g_out through DRAM). Timing-only ablations: values are WRONG by construction, never a shipping arm.
#   t1abl 2  = T1 skips the g_out matmul (and so its write)   -> the T1 side of E1
#   dmabl 16 = the CM tail writer skips its g_out reads only   -> the tail side of E1 (t2abl 4 is a no-op in the plain form)
# Legs run in one ordered lane per chip, base first and last, so the chip's clock drift cancels.
D=/home/ttuser/bzg
W=$D/bxf-gpustudy
CHIP=$1; AFTER=$2; shift 2
while kill -0 "$AFTER" 2>/dev/null; do sleep 5; done
exec >>"$W/abl-c$CHIP.log" 2>&1
echo "=== gps_abl chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/abl" "$W/tmp"
for spec in "$@"; do
  lab=${spec%%:*}; rest=${spec#*:}; t1=${rest%%:*}; dm=${rest##*:}
  echo "--- $lab [t1abl=$t1 dmabl=$dm] $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-gpustudy \
    timeout 2400 python perf/bxf_gpustudy/probe_arm1.py --label "$lab" --t1abl "$t1" --dmabl "$dm" \
      --repeat 6 --out "$W/abl/$lab-c$CHIP.json"
  rc=$?
  echo "--- $lab rc=$rc $(date -u +%FT%TZ)"
done
echo "=== gps_abl chip $CHIP done $(date -u +%FT%TZ) ==="
