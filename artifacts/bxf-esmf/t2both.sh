set -u
# bxf-esmf: T2CM's compute ablation (T2_ABL=15) and its data-movement ablation (T2_DMABL=3) are each FREE in
# the fold. Two readings that can both be true if compute and movement are balanced and perfectly
# double-buffered: remove one and the other is the same length. This runs them TOGETHER. If 15+3 drops the
# fold, the kernel is balanced and must be cut on both sides; if it does not, the call's time is neither,
# and it is fixed per-call overhead.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1
exec >>"$W/t2both-c$CHIP.log" 2>&1
echo "=== t2both chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/t2both"
run() { # label t2abl dmabl
  echo "--- $1 (t2abl=$2 dmabl=$3) $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 1800 python perf/bxf_esmf/probe_arm1.py --t2abl "$2" --dmabl "$3" --repeat 4 \
      --label "$1" --out "$W/t2both/$1.json"
  echo "--- $1 rc=$? $(date -u +%FT%TZ)"
}
run base0 0 0
run both 15 3
run dma 0 3
run cmp 15 0
run base1 0 0
run both2 15 3
echo "=== t2both done $(date -u +%FT%TZ) ==="
