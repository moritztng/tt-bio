set -u
# bxf-esmf: screen T1 knobs/levers in the fold, one process an arm (read at build). Usage: t1knob.sh CHIP TAG ARM...
# where ARM is "-" (base) or space-separated tokens: NAME=VALUE goes to probe_arm1 --set (a trimul_tail knob),
# L:+lever / L:-lever goes to --levers. Base first and last on every chip.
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
  n=$((n+1)); args=(); lev=""; lab=base
  if [ "$arm" != "-" ]; then
    for tok in $arm; do
      case "$tok" in L:*) lev="$lev${tok#L:}";; F:*) args+=("${tok#F:}");; *) args+=(--set "$tok");; esac
    done
    lab=$(echo "$arm" | tr " =:{}(),+" "_--____p" | cut -c1-60)
  fi
  [ -n "$lev" ] && args+=("--levers=$lev")
  echo "--- $n $lab $(date -u +%FT%TZ)"
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 1800 python perf/bxf_esmf/probe_arm1.py ${args[@]+"${args[@]}"} --repeat 4 \
      --label "$lab" --out "$W/$TAG/$n-$lab.json"
  echo "--- $n $lab rc=$? $(date -u +%FT%TZ)"
done
echo "=== $TAG done $(date -u +%FT%TZ) ==="
