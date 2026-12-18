set -u
# bxf-esmf: T1 alone at ESMFold2-Fast's shape (c_z 256, hidden 256, 512 tokens) under the shipping BH fast lever
# set: per-call ms of the real kernel and of each stage ablation, so T1 can be put on a roofline (bytes and FLOPs
# per call against what it takes) and the fold's 1.1-1.3 s can be read as "at a floor" or "not".
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/t1micro-c$CHIP.log" 2>&1
echo "=== t1micro chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
export TT_BIO_LEVERS="$(python -c 'from tt_bio import esmfold2_runtime as ER; print(ER.fold_levers(True))' 2>/dev/null | tail -1)"
echo "levers: $TT_BIO_LEVERS"
run() { echo "--- $* $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 900 python perf/spd_trimul/in_t1.py --ns 512 --c 256 --hidden 256 --w8 "$@"
  echo "--- rc=$? $(date -u +%FT%TZ)"; }
run --abl 639,527,112,4,2,512,16,32,64
run --fid LoFi
run --z8
echo "=== t1micro done $(date -u +%FT%TZ) ==="
