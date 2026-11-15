#!/bin/bash
# opendde-v2-quality D-ko-284: once the whF WH arm is finished on .107 (no whF slice queued or running), copy
# .107 ttB_wh_whF -> qb2 quality/wh-copy-whF (marker WHCOPY-OK). qb2 final_whF_wait.sh does the grading.
W=172.16.102.107; L=$(dirname "$0")/whF_copy_grade.log
while :; do
  n=$(timeout 60 ssh $W 'echo $(( $(ls ~/spd/pool/queue | grep -c whF) + $(pgrep -fc "opendde-v2-quality-whF") ))' 2>/dev/null)
  [ "$n" = 0 ] && break; sleep 600
done
echo "$(date -u +%FT%TZ) whF finished on .107: $(ssh $W 'grep -c "TT-DONE.* F .* rc=0" ~/conf/opendde-v2/quality/wh-runs-whF.log') rc=0 folds" >> $L
timeout 7200 ssh $W 'cd ~/conf/opendde-v2/quality && tar cf - ttB_wh_whF' | \
  timeout 7200 ssh qb2 'mkdir -p ~/conf/opendde-v2/quality/wh-copy-whF && cd ~/conf/opendde-v2/quality/wh-copy-whF && tar xf -'
rc=$?; echo "$(date -u +%FT%TZ) copy rc=$rc" >> $L
a=$(ssh $W 'cd ~/conf/opendde-v2/quality && find ttB_wh_whF -type f | wc -l'); b=$(ssh qb2 'cd ~/conf/opendde-v2/quality/wh-copy-whF && find ttB_wh_whF -type f | wc -l')
echo "$(date -u +%FT%TZ) files .107=$a qb2=$b" >> $L
[ $rc = 0 ] && [ "$a" = "$b" ] && ssh qb2 'touch ~/conf/opendde-v2/quality/wh-copy-whF/WHCOPY-OK' && echo "$(date -u +%FT%TZ) WHCOPY-OK" >> $L
