set -u
WT=/home/ttuser/bxf/bxf-mol1-abc
PY=/home/ttuser/bzg/env/bin/python3
cd "$WT" || exit 1
SHA=$(git rev-parse --short HEAD)
echo "tree sha=$SHA"

BASE="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2-ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t1b8_near+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32+triatt_ln_b8+triatt_ln_b8g+trimul_t1_wstream+ws_bh_chunks"
CAND="$BASE+ws_lofi+triatt_lofi"
S512="9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512"
S11="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ"

# ---------- chip 16: within-chip ABBA rate, main vs CAND vs CAND+c448g2 ----------
O16=$WT/artifacts/bxf-mol1/abba_cand_c16; mkdir -p "$O16"
cat > "$O16/run.sh" <<EOF
#!/usr/bin/env bash
set -u
cd $WT
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=/home/ttuser/bzg/metal-cache-c16
export TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$WT
leg() {
  echo "=== LEG \$1 START \$(date -u +%FT%TZ) ===" >> $O16/run.log
  timeout 3000 $PY perf/bxf_mol1/rate.py --width 4 --no-overlap --size 512 --target cdk2x2 \\
    --warmup 1 --duration-s 120 --min-folds 4 --max-folds 8 \\
    --levers="\$2" --label "\$1" --out "$O16/\$1.json" >> $O16/run.log 2>&1
  echo "=== LEG \$1 DONE rc=\$? \$(date -u +%FT%TZ) ===" >> $O16/run.log
}
leg mainA "-trimul_t1_c448g2"
leg candB "$CAND"
leg mainA2 "-trimul_t1_c448g2"
leg candB2 "$CAND"
leg cand_g2 "$CAND+trimul_t1_c448g2"
echo "=== ALL DONE \$(date -u +%FT%TZ) ===" >> $O16/run.log
EOF
chmod +x "$O16/run.sh"
( setsid nohup "$O16/run.sh" > "$O16/nohup.log" 2>&1 & )
sleep 1; echo "chip16 abba launched: $O16"

# ---------- chip 4: paired s512 grade of CAND ----------
O4=$WT/artifacts/bxf-mol1/grade_cand_s512_c4; mkdir -p "$O4"
cat > "$O4/run.sh" <<EOF
#!/usr/bin/env bash
set -u
cd $WT
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=/home/ttuser/bzg/metal-cache-c4
export TT_BIO_LEASE_CARDS=4 TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$WT
echo "=== ptest s512 START \$(date -u +%FT%TZ) sha=$SHA ===" >> $O4/run.log
timeout 14400 $PY perf/spd/bench.py --model mol1 --out "$O4/ptest" --chip 4 \\
  --arm "ptest:L=$CAND" --inputs "$S512" --seed 101 --warm 3 \\
  --data /home/ttuser/bxf/spd-data > "$O4/ptest.log" 2>&1
echo "=== ptest s512 DONE rc=\$? lines=\$(wc -l < $O4/ptest/bench.jsonl 2>/dev/null || echo 0) \$(date -u +%FT%TZ) ===" >> $O4/run.log
echo "=== nbase s512 START \$(date -u +%FT%TZ) ===" >> $O4/run.log
timeout 14400 $PY perf/spd/bench.py --model mol1 --out "$O4/nbase" --chip 4 \\
  --arm "nbase:L=-trimul_t1_c448g2" --inputs "$S512" --seed 101 --warm 3 \\
  --data /home/ttuser/bxf/spd-data > "$O4/nbase.log" 2>&1
echo "=== nbase s512 DONE rc=\$? lines=\$(wc -l < $O4/nbase/bench.jsonl 2>/dev/null || echo 0) \$(date -u +%FT%TZ) ===" >> $O4/run.log
EOF
chmod +x "$O4/run.sh"
( setsid nohup "$O4/run.sh" > "$O4/nohup.log" 2>&1 & )
sleep 1; echo "chip4 s512 grade launched: $O4"

# ---------- chip 6: paired s11 grade of CAND ----------
O6=$WT/artifacts/bxf-mol1/grade_cand_s11_c6; mkdir -p "$O6"
cat > "$O6/run.sh" <<EOF
#!/usr/bin/env bash
set -u
cd $WT
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=/home/ttuser/bzg/metal-cache-c6
export TT_BIO_LEASE_CARDS=6 TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$WT
echo "=== ptest s11 START \$(date -u +%FT%TZ) sha=$SHA ===" >> $O6/run.log
timeout 14400 $PY perf/spd/bench.py --model mol1 --out "$O6/ptest" --chip 6 \\
  --arm "ptest:L=$CAND" --inputs "$S11" --seed 101 --warm 3 \\
  --data /home/ttuser/bxf/spd-data > "$O6/ptest.log" 2>&1
echo "=== ptest s11 DONE rc=\$? lines=\$(wc -l < $O6/ptest/bench.jsonl 2>/dev/null || echo 0) \$(date -u +%FT%TZ) ===" >> $O6/run.log
echo "=== nbase s11 START \$(date -u +%FT%TZ) ===" >> $O6/run.log
timeout 14400 $PY perf/spd/bench.py --model mol1 --out "$O6/nbase" --chip 6 \\
  --arm "nbase:L=-trimul_t1_c448g2" --inputs "$S11" --seed 101 --warm 3 \\
  --data /home/ttuser/bxf/spd-data > "$O6/nbase.log" 2>&1
echo "=== nbase s11 DONE rc=\$? lines=\$(wc -l < $O6/nbase/bench.jsonl 2>/dev/null || echo 0) \$(date -u +%FT%TZ) ===" >> $O6/run.log
EOF
chmod +x "$O6/run.sh"
( setsid nohup "$O6/run.sh" > "$O6/nohup.log" 2>&1 & )
sleep 1; echo "chip6 s11 grade launched: $O6"

sleep 20
ps -eo pid,etime,args | grep -E "abba_cand_c16|grade_cand_s512_c4|grade_cand_s11_c6" | grep -v grep | cut -c1-120
