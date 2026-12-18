set -u
# bxf-esmf: WHAT T2CM spends its 2.35 ms a call on. The fold is device-bound (L1 closed it), its data
# movement is free (pass 11) and its einsum fidelity is worth 0.08 s (pass 11) - so the time is inside the
# tail's compute phases, and T2_ABL names them: 1 LN, 2 p GEMM, 4 gate GEMM + sigmoid, 8 epilogue.
# One process an arm (a build-time knob), base repeated at the end so drift cannot pay for a result.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/t2abl-c$CHIP.log" 2>&1
echo "=== t2abl chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/t2abl"
for arm in 0 1 2 4 8 15 0; do
  OUT="$W/t2abl/a$arm.json"
  [ -f "$OUT" ] && OUT="$W/t2abl/a${arm}b.json"
  echo "--- t2abl=$arm $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 1800 python perf/bxf_esmf/probe_arm1.py --t2abl "$arm" --repeat 4 \
      --label "t2abl$arm" --out "$OUT"
  echo "--- t2abl=$arm rc=$? $(date -u +%FT%TZ)"
done
echo "=== t2abl done $(date -u +%FT%TZ) ==="
