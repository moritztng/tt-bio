#!/bin/bash
# Detached WH walk on one JapanFold Galaxy: take a 2-chip reserved lend (agent lend/reserve, never recalled early, at
# most 5 h), flock both chips the way opendde_v2_private_agent.sh serve does, and walk opendde-v2 on them in parallel:
# chip A the rungs 1088 1216 1344 1472, chip B 1152 1280 1408 1536. The ceiling is the largest rung with every rung at
# or below it clean. The reserve is dropped at the end. Files stay under ~/conf/opendde-v2 (700, embargo).
# usage on the box: setsid nohup bash wh.sh > /dev/null 2>&1 < /dev/null &
set -u
K=~/conf/opendde-v2; C=$K/ceiling; T=$C/tree; O=$C/walk; L=~/japanfold/state/agent/lend; BY=opendde-v2-ceiling
mkdir -p $O; exec >> $O/run.log 2>&1
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
say() { echo "$(date -u +%FT%TZ) $*"; }
python3 - $L/reserve "$BY" <<'PY' || { say "reserve held by someone else"; exit 4; }
import json, os, sys, time
p, by = sys.argv[1], sys.argv[2]
try: cur = json.load(open(p))
except Exception: cur = {}
if (cur.get("until") or 0) > time.time() and cur.get("by") != by: sys.exit(1)
open(p + ".tmp", "w").write(json.dumps({"chips": 2, "until": time.time() + 5 * 3600, "by": by}))
os.replace(p + ".tmp", p)
PY
say "reserve written, waiting for 2 reserved lends"
got=()
for i in $(seq 900); do
  for f in $L/*.lent; do
    [ -e "$f" ] || continue; c=$(basename "$f" .lent); [[ " ${got[*]} " == *" $c "* ]] && continue
    [ -e ~/spd/locks/chip$c.BAD ] && continue
    python3 -c 'import json,sys,time;d=json.load(open(sys.argv[1]));sys.exit(not((d.get("reserved_until") or 0)>time.time() and d.get("recall_at") is None))' "$f" 2>/dev/null || continue
    exec {fd}<>~/spd/locks/chip$c.lock
    if flock -n $fd; then got+=("$c"); else exec {fd}<&-; fi
    [ ${#got[@]} -ge 2 ] && break 2
  done
  sleep 2
done
drop() { grep -q "\"by\": \"$BY\"" $L/reserve 2>/dev/null && rm -f $L/reserve; say "reserve dropped"; }
[ ${#got[@]} -ge 2 ] || { say "NO CHIPS: ${#got[@]} of 2 in 30 min"; drop; exit 4; }
say "chips ${got[*]} held, tree $(git -C $T rev-parse --short HEAD)"
walk() {  # chip rungs
  cd $C && PYTHONPATH=$T TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair-tt/ccd_table.npz timeout 17000 \
    python $T/perf/opendde_v2/ceiling/walk.py --card $1 --checkpoint $K/fair-tt/opendde_v2_rc_bf16.pt \
    --python "$(command -v python)" --out $O/c$1 --rungs $2 > $O/c$1.out 2>&1
  say "chip $1 walk rc $?"
}
walk ${got[0]} 1088,1216,1344,1472 &
walk ${got[1]} 1152,1280,1408,1536 &
wait
drop
say "WH WALK END"
