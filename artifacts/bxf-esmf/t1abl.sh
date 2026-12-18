set -u
# bxf-esmf: WHAT T1 (gin_moved) spends its 2.36 ms a call on. GIN_MOVE_ABL bits: 1 sigmoid, 2 the p*g gate
# epilogue, 4 the writer's gather + write, 8 the reader's x reads, 16 the matmul blocks. One process an arm
# (build-time knob), base first and last so drift cannot pay for a result.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/t1abl-c$CHIP.log" 2>&1
echo "=== t1abl chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/t1abl"
for arm in 0 16 1 2 4 8 0; do
  OUT="$W/t1abl/a$arm.json"
  [ -f "$OUT" ] && OUT="$W/t1abl/a${arm}b.json"
  echo "--- t1abl=$arm $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 1800 python perf/bxf_esmf/probe_arm1.py --t1abl "$arm" --repeat 4 \
      --label "t1abl$arm" --out "$OUT"
  echo "--- t1abl=$arm rc=$? $(date -u +%FT%TZ)"
done
echo "=== t1abl done $(date -u +%FT%TZ) ==="
