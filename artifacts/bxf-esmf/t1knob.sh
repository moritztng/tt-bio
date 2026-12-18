set -u
# bxf-esmf: screen T1's bit-exact A/B knobs in the fold. T1 costs the fold 1.1-1.3 s; its movement floor is
# the writer gather (-0.55 with compute off), its compute floor the [a|b] matmuls + gate sigmoid. One process
# an arm (knobs are read at build). Usage: t1knob.sh CHIP TAG ARM... where ARM is "-" (base) or a
# space-separated list of NAME=VALUE passed to probe_arm1 --set.
D=/home/ttuser/bzg
W=$D/bxf-esmf
CHIP=$1; TAG=$2; shift 2
exec >>"$W/$TAG-c$CHIP.log" 2>&1
echo "=== $TAG chip $CHIP start $(date -u +%FT%TZ) pid=$$ ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt"
export TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
mkdir -p "$W/$TAG"
n=0
for arm in "$@"; do
  n=$((n+1)); sets=(); lab=base
  if [ "$arm" != "-" ]; then for kv in $arm; do sets+=(--set "$kv"); done; lab=$(echo "$arm" | tr " =" "_-"); fi
  echo "--- $n $lab $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 1800 python perf/bxf_esmf/probe_arm1.py ${sets[@]+"${sets[@]}"} --repeat 4 \
      --label "$lab" --out "$W/$TAG/$n-$lab.json"
  echo "--- $n $lab rc=$? $(date -u +%FT%TZ)"
done
echo "=== $TAG done $(date -u +%FT%TZ) ==="
