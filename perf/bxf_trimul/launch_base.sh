#!/bin/bash
# bxf-trimul: base pricing on .33. One chain per chip: launch_base.sh <chip> <job>
#   t1   in_t1.py at every c_z this row prices, real T1 then ABL 4 (no [a|b] matmul) and 96 (no gather, no writes)
#   t2   t2cm.py at every c_z
#   fold probe_arm1.py ESMFold2-Fast base, warm median of 4
set -u
D=/home/ttuser/bzg; W=$D/bxf-trimul; CHIP=$1; JOB=$2
exec >>"$W/base-$JOB-c$CHIP.log" 2>&1
echo "=== $JOB chip $CHIP start $(date -u +%FT%TZ) pid=$$ sha=$(git -C $W/wt rev-parse --short HEAD) ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt" TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-trimul
ESM="$(python -c 'from tt_bio import esmfold2_runtime as ER; print(ER.fold_levers(True))' 2>/dev/null | tail -1)"
echo "fold levers: $ESM"
R="timeout 1800 python perf/bxf_trimul/clk_run.py"
case "$JOB" in
  t1) for c in 256 320 448 512; do echo "--- c=$c $(date -u +%FT%TZ)"
        $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns 256,512 --reps 10 --abl 4,96 --out $W/t1_c$c.jsonl; echo "rc=$?"; done;;
  t2) for c in ${CZ:-256 320 448 512}; do echo "--- c=$c $(date -u +%FT%TZ)"
        # trimul_t2w is what admits a wide key (t2_key: kt == nt > 8 only under that lever). Without it T2
        # declines every c_z > 256 call with key=<kt>x<nt>, which is why the first t2 pass served nothing.
        L="$ESM"; [ "$c" != 256 ] && L="$ESM+trimul_t1_c$c+trimul_t2w"
        $R perf/spd_trimul/t2cm.py --c $c --ns 256,512 --reps 10 --base "$L-trimul_t2cm" --out $W/t2w_c$c.jsonl; echo "rc=$?"; done;;
  t2mb) # is T2's wide-key rows-per-block (Mb) bit-identical, and does a smaller block clear the static-CB
        # clash that killed c_z 320/448/512? c320 is the only key with a legal smaller Mb (nt=10: 4 or 2).
        for c in ${CZ:-320 448 512}; do for mb in ${MBS:-4 2 1}; do
          echo "--- c=$c mb=$mb $(date -u +%FT%TZ)"
          TT_BIO_T2_MB=$mb $R perf/spd_trimul/t2cm.py --c $c --ns 512 --reps 6 --base "$ESM+trimul_t1_c$c+trimul_t2w-trimul_t2cm" --out $W/t2mb_c$c.jsonl
          rc=$?; echo "rc=$rc"; done; done;;
  sbw) # compute side alone (ABL 112 = all movement off; 116 also drops the [a|b] matmul) vs matmul block width and
       # fidelity, in the fold's exact T1 config: tests whether the [a|b] matmul is unpacker-bound
       K="T1_PSIG=1,T1_G8=1,T1_B8=1,T1_B8_IL16=1"
       for c in ${CZ:-256 448 512}; do export TT_BIO_LEVERS="$ESM"; [ "$c" != 256 ] && TT_BIO_LEVERS="$ESM+trimul_t1_c$c"
         for s in 4 2 1; do echo "--- c=$c sbw=$s fid=HiFi2 levers=$TT_BIO_LEVERS $(date -u +%FT%TZ)"
         $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns 512 --reps 10 --fid HiFi2 --w8 --set "$K,T1_SBW=$s" --abl 112,116 --out $W/sbw_c$c.jsonl; echo "rc=$?"; done
         echo "--- c=$c sbw=4 fid=LoFi $(date -u +%FT%TZ)"
         $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns 512 --reps 10 --fid LoFi --w8 --set "$K" --abl 112,116 --out $W/sbw_c$c.jsonl; echo "rc=$?"; done;;
  abl) # esmf's t1micro2 stage table, at the wide c_z keys (fold levers + trimul_t1_c<c>, bfp8 weights, HiFi2)
       K="T1_PSIG=1,T1_G8=1,T1_B8=1,T1_B8_IL16=1"
       for c in ${CZ:-448}; do export TT_BIO_LEVERS="$ESM"; [ "$c" != 256 ] && TT_BIO_LEVERS="$ESM+trimul_t1_c$c"
         echo "--- c=$c abl levers=$TT_BIO_LEVERS $(date -u +%FT%TZ)"
         $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns 512 --reps 10 --fid HiFi2 --w8 --set "$K" \
           --abl ${ABLS:-639,527,112,116,624,559,543,591,1,2,4,16,32,64,512} --out $W/abl_c$c.jsonl; echo "rc=$?"; done;;
  sig) # T1 gate sigmoid form (SIGPOLY_OV 1 poly8 = fold default, 2 poly6, 3 BH LUT2, 4 BH zero-leak LUT2) at the
       # fold's T1 config, movement on; error vs float64 per arm. Sigmoid is 0.79 ms of c256's 2.27 ms compute side.
       K="T1_PSIG=1,T1_G8=1,T1_B8=1,T1_B8_IL16=1"
       for c in ${CZ:-256}; do export TT_BIO_LEVERS="$ESM"; [ "$c" != 256 ] && TT_BIO_LEVERS="$ESM+trimul_t1_c$c"
         for v in ${ARMS:-1 2 3 4 1}; do echo "--- c=$c SIGPOLY_OV=$v $(date -u +%FT%TZ)"
           $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns 512 --reps 10 --fid HiFi2 --w8 --set "$K,SIGPOLY_OV=$v${KX:+,$KX}" \
             --out $W/sig_c$c.jsonl; echo "rc=$?"; done; done;;
  ws) # T1_WSTREAM (single-launch weight-streaming T1 via multicast): base, ws, base, ws; w8 and bf16 weights
       K="T1_PSIG=1,T1_G8=1,T1_B8=1,T1_B8_IL16=1"
       WFLAG="--w8"; [ "${W8:-1}" = 0 ] && WFLAG=""
       for c in ${CZ:-448 512}; do export TT_BIO_LEVERS="$ESM"; [ "$c" != 256 ] && TT_BIO_LEVERS="$ESM+trimul_t1_c$c"
         for k in ${ARMS:-0 1 0 1}; do echo "--- c=$c w8=${W8:-1} ws=$k $(date -u +%FT%TZ)"
           $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns ${NS:-256,512} --reps 10 --fid HiFi2 $WFLAG --set "$K,T1_WSTREAM=$k"              --out $W/ws_c${c}_w${W8:-1}.jsonl; rc=$?; echo "rc=$rc"; done; done;;
  xn8) # T1_XN8 (xn stored bfp8 between channel-group launches): base, knob, base; each graded vs float64
       K="T1_PSIG=1,T1_G8=1,T1_B8=1,T1_B8_IL16=1"
       for c in ${CZ:-448}; do export TT_BIO_LEVERS="$ESM"; [ "$c" != 256 ] && TT_BIO_LEVERS="$ESM+trimul_t1_c$c"
         for k in 0 1 0 1; do echo "--- c=$c xn8=$k $(date -u +%FT%TZ)"
           $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns 256,512 --reps 10 --fid HiFi2 --w8 --set "$K,T1_XN8=$k" \
             --out $W/xn8_c$c.jsonl; echo "rc=$?"; done; done;;
  t2p4) # T2CM past its planner caps at the wide keys (row parts <= 4, stage gate 0.95 x L1): does it fit beside the
        # live tensors, is it bit-exact, and does it beat T2 + reblock_permute_back (Blackhole ships max 2 parts, 0.85)
        for c in ${CZ:-448 512}; do echo "--- c=$c $(date -u +%FT%TZ)"
          $R perf/bxf_trimul/t2cm_wide.py --maxp 4 --gate ${GATE:-0.95} -- --c $c --ns 512 --reps 10 --base "$ESM+trimul_t1_c$c+trimul_t2w-trimul_t2cm" --out $W/t2p4_c$c.jsonl
          rc=$?; echo "rc=$rc"; done;;
  mol1cm) # T2's wide-key block picked so T2CM fits (T2_FIT_CM, c_z 320 Mb 4 -> 2) in Mol-1's fold: base = knob off
       for a in ${ARMS:-base cm cm base}; do F=1; [ "$a" = base ] && F=0
         echo "--- mol1cm $a T2_FIT_CM=$F $(date -u +%FT%TZ)"
         TT_BIO_T2_FIT_CM=$F timeout 2400 python perf/spd/bench.py --model mol1 --chip $CHIP --arm "$a:fast" --inputs ${INP:-9TH6_512} \
           --seed 101 --warm 3 --data /home/ttuser/bxf/spd-data --out $W/mol1cm/$a-c$CHIP-$(date +%H%M%S); echo "rc=$?"; done;;
  mol1) # lever LV (default trimul_t1_xn8) in the Mol-1 fold (its c_z 448 pairmixer runs T1 as channel groups): ARMS in
       # order, one process each, warm 3 on one 512-token input. reach.trimul_t1_ws counts wstream's served calls.
       LV=${LV:-trimul_t1_xn8}; O=$W/mol1; [ "$LV" != trimul_t1_xn8 ] && O=$W/mol1-$LV
       for a in ${ARMS:-base lv lv base}; do L=""; [ "$a" != base ] && L=":L=+$LV"
         echo "--- mol1 $a $LV $(date -u +%FT%TZ)"
         timeout 2400 python perf/spd/bench.py --model mol1 --chip $CHIP --arm "$a:fast$L" --inputs ${INP:-9TH6_512} \
           --seed 101 --warm 3 --data /home/ttuser/bxf/spd-data --out $O/$a-c$CHIP-$(date +%H%M%S); echo "rc=$?"; done;;
  ddev2) # trimul_t1_xn8 in OpenDDE v2's fold (c_z = 512 pair: T1 plans several channel groups). Both arms arm
       # trimul_t1_c512 explicitly: this branch predates main's dd186b30b, which put it in the BH --fast set, so
       # without it T1 declines every call and the lever has nothing to act on.
       for a in ${ARMS:-base xn8 xn8 base}; do L="+trimul_t1_c512"; [ "$a" = xn8 ] && L="$L+trimul_t1_xn8"
         echo "--- ddev2 $a levers=$L $(date -u +%FT%TZ)"
         timeout 2400 python perf/spd/bench.py --model opendde --chip $CHIP --arm "$a:fast:L=$L" --inputs ${INP:-9TH6_512} \
           --seed 101 --warm 3 --data /home/ttuser/bxf/spd-data --out $W/ddev2/$a-c$CHIP-$(date +%H%M%S); echo "rc=$?"; done;;
  fold) timeout 3600 python perf/bxf_esmf/probe_arm1.py --out $W/fold_base.json --label base --repeat 4; echo "rc=$?";;
esac
echo "=== done $(date -u +%FT%TZ) ==="
