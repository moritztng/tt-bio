set -u
# bxf-esmf: T1 alone at ESMFold2-Fast's shape in the FOLD's exact T1 config (HiFi2 fidelity, bfp8 weights,
# packer-thread sigmoid, bfp8 g_out, bfp8 a/b incl. 16-row items): per-call ms of the real kernel and of each
# stage ablation, to read the fold's T1 share as "at a floor" or "headroom". t1micro.sh ran at HiFi4 without
# these knobs, so it overstated compute.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/t1micro2-c$CHIP.log" 2>&1
echo "=== t1micro2 chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
export TT_BIO_LEVERS="$(python -c 'from tt_bio import esmfold2_runtime as ER; print(ER.fold_levers(True))' 2>/dev/null | tail -1)"
echo "levers: $TT_BIO_LEVERS"
FOLD=T1_PSIG=1,T1_G8=1,T1_B8=1,T1_B8_IL16=1
run() { echo "--- $* $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 900 python perf/spd_trimul/in_t1.py --ns 512 --c 256 --hidden 256 --w8 "$@"
  echo "--- rc=$? $(date -u +%FT%TZ)"; }
run --fid HiFi2 --set $FOLD --abl 639,527,112,4,2,1,8,512,16,32,64,543,559,591,116,624
run --fid LoFi --set $FOLD
run --fid HiFi2 --set T1_PSIG=1,T1_G8=1
echo "=== t1micro2 done $(date -u +%FT%TZ) ==="
