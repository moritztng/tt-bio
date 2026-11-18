#!/bin/bash
# D-ko-284: final both-arch grade = BH ttB_bh_stk (842d384ed) + WH whF (8da4144a8). Replaces final_stk_wait.sh (WH stk arm superseded).
# WH alone once its copy lands (grade/final_whF_wh), both arms once every BH fold settled (grade/final_stk).
Q=$HOME/conf/opendde-v2/quality; cd $Q; WH=$Q/wh-copy-whF/ttB_wh_whF
until [ -f wh-copy-whF/WHCOPY-OK ] || [ "$(python3 kq_left.py CASES.json ttB_bh_stk)" = 0 ]; do sleep 300; done
if [ -f wh-copy-whF/WHCOPY-OK ]; then ./grade_stk.sh final_whF_wh wh $WH; echo "$(date -u +%FT%TZ) WHF-GRADED" >> final_stk_wait.log; fi
until [ -f wh-copy-whF/WHCOPY-OK ]; do sleep 300; done
until [ "$(python3 kq_left.py CASES.json ttB_bh_stk)" = 0 ]; do sleep 300; done
./grade_stk.sh final_stk both $WH; echo "$(date -u +%FT%TZ) FINAL-STK-GRADED" >> final_stk_wait.log
