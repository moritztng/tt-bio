#!/bin/bash
# Submit ONE prio-1 lend-pool job for rfn-wh-t1-lut2z-triin (strictly <= 1 queued/running job).
set -eu
SHA=${1:?sha10}
BOX=${BOX:-ubuntu@172.16.102.103}
TAG=${TAG:-full}
CAP_S=${CAP_S:-10800}
ROW=rfn-wh-t1-lut2z-triin

live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: $ROW already has a queued or running job on $BOX:" >&2
  echo "$live" >&2
  exit 1
fi

TMP=$(mktemp /tmp/1-${ROW}-${TAG}.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-t1-lut2z-triin: WH opt-in t1_lut2z_ns ABBA + smokes + n=32 grade, tree t$SHA
# mem: 16
# cap: $CAP_S
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/full/ALL_DONE" ] && exit 0
TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_t1_lut2z_triin/run_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-${TAG}.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-${TAG}.sh (tree t$SHA) on $BOX"
