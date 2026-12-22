#!/bin/bash
# Submit ONE prio-1 .103 lend-pool job for rfn-wh-t1-or-v2 Stage 4 (smokes + n=32 grade).
set -eu
SHA=${1:?sha10}
BOX=${BOX:-ubuntu@172.16.102.103}
ROW=rfn-wh-t1-or-v2

for b in ubuntu@172.16.102.103 ubuntu@172.16.102.108; do
  live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$b" \
    "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-' | grep -v grep || true")
  if [ -n "$live" ]; then
    echo "ABORT: $ROW already has a queued or running job on $b:" >&2
    echo "$live" >&2
    exit 1
  fi
done

TMP=$(mktemp /tmp/1-${ROW}-stage4.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-t1-or-v2: WH T1OR v2 Stage 4 (auto WH v2 smokes + n=32 grade), tree t$SHA
# mem: 24
# cap: 5400
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/stage4/ALL_DONE" ] && exit 0
TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_t1_or_v2/run_stage4_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-stage4.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-stage4.sh (tree t$SHA) on $BOX"
