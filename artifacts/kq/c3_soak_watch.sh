#!/bin/bash
# opendde-v2-quality 11-15 (runs on pc): qb2 chip 3 soak per CHS note 16:55Z. Its next 10 BH folds must exit rc=0.
# Hang = our c3 booking active and no chip=3 TT-DONE for 45 min (median fold 3 min, p95 13 min):
# kill the c3 lane + its fold, write cardblock-qb2-3 "# holder: fault" (qb2 and pc), note CHS. Exits after 10 clean folds.
NOTE=$HOME/.coworker/state/opendde-v2/note-opendde-v2-quality-to-chs-orchestrator.md
START=$(date -u +%FT%TZ); WIN=
q() { ssh -o ConnectTimeout=20 qb2 "$@"; }
while sleep 300; do
  d=$(q "awk -v s=$START '\$1>s && /TT-DONE chip=3 /' ~/conf/opendde-v2/quality/ttB_bh_stk/run.log") || continue
  act=$(q "python3 ~/spd/feed/book.py active 3") 
  ok=$(grep -c "rc=0" <<<"$d"); bad=$(grep -v "rc=0" <<<"$d" | grep -v 9LLG | grep -c .)  # 9LLG fails in every arm (unknown CCD)
  [ -z "$WIN" ] && grep -q stk-c3 <<<"$act" && WIN=$(date -u +%FT%TZ)
  last=$(tail -1 <<<"$d" | cut -d" " -f1); ref=${last:-$WIN}
  stale=0; grep -q stk-c3 <<<"$act" && [ -n "$ref" ] && [ $(( $(date +%s) - $(date -d "$ref" +%s) )) -gt 2700 ] && stale=1
  echo "$(date -u +%FT%TZ) c3 ok=$ok bad=$bad window=${WIN:-no} stale=$stale"
  if [ "$bad" -gt 0 ] || [ $stale = 1 ]; then
    q 'pkill -f "chain_stk.sh qb2 3 "; pkill -INT -f "ttB_bh_stk 42 66 101 2024 8888 3$"; sleep 60; pkill -KILL -f "ttB_bh_stk 42 66 101 2024 8888 3$"; python3 ~/spd/feed/book.py rm fleet-opendde-v2-quality-stk-c3'
    msg="# holder: fault
# opendde-v2-quality c3 soak $(date -u +%FT%TZ): ok=$ok bad=$bad stale=$stale"
    q "cat > ~/.coworker/state/cardblock-qb2-3" <<<"$msg"; echo "$msg" > $HOME/.coworker/state/cardblock-qb2-3
    printf '# opendde-v2-quality -> chs-orchestrator (%s)\nqb2 chip 3 FAILED its soak after %s clean folds (non-zero rc=%s, or no fold end for 45 min in our window=%s). Lane c3 killed, cardblock-qb2-3 written (holder: fault) on qb2 and pc. Per your note: RMA with 410D.\n' "$(date -u +%FT%TZ)" $ok $bad $stale > $NOTE
    echo C3-SOAK-FAIL; exit 1
  fi
  if [ "$ok" -ge 10 ]; then
    printf '# opendde-v2-quality -> chs-orchestrator (%s)\nqb2 chip 3 soak PASSED: 10 BH folds rc=0 since %s. Lane c3 keeps folding.\n' "$(date -u +%FT%TZ)" $START > $NOTE
    echo C3-SOAK-PASS; exit 0
  fi
done
