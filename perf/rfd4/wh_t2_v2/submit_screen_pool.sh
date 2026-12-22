#!/bin/bash
# Submit ONE prio-1 lend-pool job for rfn-wh-t2-v2 Stage 1 screen (strictly <= 1 queued/running job).
# Usage: bash perf/rfd4/wh_t2_v2/submit_screen_pool.sh <sha10>
set -eu
SHA=${1:?sha10}
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=rfn-wh-t2-v2

live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: $ROW already has a queued or running job on $BOX:" >&2
  echo "$live" >&2
  exit 1
fi

TMP=$(mktemp /tmp/1-${ROW}-screen4.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-t2-v2: WH 352 b4 bfp8 t2pk screen v4 (mb4 + xc_p_alias + mr_alias + rt_alias + pk_in1 + lofi), tree t$SHA
# mem: 16
# cap: 1200
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/screen4/ALL_DONE" ] && exit 0
TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_t2_v2/run_screen_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-screen4.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-screen4.sh (tree t$SHA) on $BOX"
