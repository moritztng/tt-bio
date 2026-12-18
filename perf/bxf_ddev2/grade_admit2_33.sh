#!/usr/bin/env bash
# bxf-ddev2: the admit-width grade the orchestrator asked for (note 23:3xZ item 2). dit_act_l1's L1
# chain budget only ADMITS L1 at 1-2 samples; at the shipped cap of 5 it declines and the arm is main,
# which is why the 512 grade came out bit-identical. So grade it at --samples 2, on the 11-set, where
# the lever actually fires -- and on the MERGED MAIN tree, which now carries both the budget and the
# DIT17 block. Base arm = main --fast with dit_act_l1 off; test arm = main --fast as shipped.
set -u
L=/home/ttuser/bxf/ddev2-ditact/perf/bxf_ddev2/leg33.sh
export WT_OVERRIDE=/home/ttuser/bxf/ddev2-mainA
export OUTROOT=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/grade_admit2
G1=9TH6,9W89,9W8A; G2=9TY2,9W3L,9LV4; G3=9LLG,28VJ,9HL2; G4=9DBP,9PCQ
launch() { nohup setsid bash "$L" "$1" "$2" "$3" "$4" 2 def 3 > /dev/null 2>&1 < /dev/null & }
BASE="fastnoactl1:fast:L=-dit_act_l1"
TEST="fastmain:fast"
launch 0  base-admit2/c0  "$BASE" "$G1"
launch 1  base-admit2/c1  "$BASE" "$G2"
launch 2  base-admit2/c2  "$BASE" "$G3"
launch 3  base-admit2/c3  "$BASE" "$G4"
launch 5  test-admit2/c5  "$TEST" "$G1"
launch 13 test-admit2/c13 "$TEST" "$G2"
launch 14 test-admit2/c14 "$TEST" "$G3"
launch 24 test-admit2/c24 "$TEST" "$G4"
echo "grade_admit2 launched $(date -u +%FT%TZ)"
