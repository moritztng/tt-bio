#!/bin/bash
# opendde-v2-whperf2 pool job: same-chip A/B of `tt-bio predict` flag sets on one WH chip, 1024 (L: 1 cold + 1 warm)
# then 512 (A: 1 cold + 2 warm), arms interleaved A B | B A so drift does not favour one side.
# usage (pool job body): W=<box dir> TREE=<tree dir> OUT=<out dir> ARMS="base: trace:--trace" bash ab.sh
# An arm is NAME:FLAGS[:ENV] (FLAGS may be empty; separate several flags with commas; ENV is one VAR=value exported
# for the arm, e.g. TT_BIO_LEVERS=a,b). Resumable per (arm, size). A pool recall restarts the (arm, size) from its cold
# fold, so every fold a killed pass finished is kept first in <arm>/ledger-<phase>-<size>.jsonl (chip and pass tagged).
set -u
: "${W:?}" "${TREE:?}" "${OUT:?}" "${ARMS:?}"
done_(){ python3 -c "import json,sys; sys.exit(0 if any(json.loads(l).get('round')==int(sys.argv[2]) for l in open(sys.argv[1])) else 1)" "$1/runs.jsonl" "$2" 2>/dev/null; }
mkdir -p "$OUT"; echo "$(date -u +%FT%TZ) chip $CHIP pass" >> "$OUT/passes.log"
export K=$HOME/conf/opendde-v2/fair-tt/gate TT_BIO_LEASE_HOLDER=opendde-v2-whperf2
fwd=$ARMS; rev=$(echo $ARMS | tr ' ' '\n' | tac | tr '\n' ' ')
run(){  # run arm size phase lastround
  local name=${1%%:*} rest=${1#*:} S=$2 ph=$3 last=$4 J flags aenv=
  flags=${rest%%:*}; [[ $rest == *:* ]] && aenv=${rest#*:}
  case $S in 1024) J=k1024_7wux.json ;; 512) J=k512_9fm7.json ;; esac
  done_ "$OUT/$name/$ph-$S" $last && return
  [ -s "$OUT/$name/$ph-$S/runs.jsonl" ] && python3 -c "
import json,sys
with open(sys.argv[2],'a') as o:
  for l in open(sys.argv[1]):
    r=json.loads(l)
    if 'seed' in r: r['killed_pass']=sys.argv[3]; o.write(json.dumps(r)+'\\n')" \
    "$OUT/$name/$ph-$S/runs.jsonl" "$OUT/$name/ledger-$ph-$S.jsonl" "$(date -u +%FT%TZ)"
  rm -rf "$OUT/$name/$ph-$S" "$OUT/$name/$ph-$S.log"
  if [ $ph = L ]; then e="SIZES_L=$S:$J"; else e="SIZES=$S:$J"; fi
  env "$e" ARM=whperf2-$name CLI_EXTRA="${flags//,/ }" ARM_ENV="$aenv" bash "$TREE/perf/opendde_v2/census/wh_pool.sh" "$OUT/$name" $ph
}
for a in $fwd; do run "$a" 1024 L 1; done
for a in $rev; do run "$a" 512 A 2; done
