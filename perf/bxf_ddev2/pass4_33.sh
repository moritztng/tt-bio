#!/usr/bin/env bash
# bxf-ddev2 pass 4 on the repaired tree (main 0f9408875 + the dit_act_l1 chain budget):
#  (a) pLDDT bisect of the pass-2 stack AT THE GRADED WIDTH (--samples 5, shipped cap). The stack
#      drops pLDDT 0.048-0.054 systematically; a B=1 bisect says nothing about the cell's width
#      (bxf-mol1, campaign rule 2), so every leg here runs the shipped shape.
#  (b) the sampler census ruling 1218n item 5 asks for: edm_sample is 49 % of a width-16 fold and
#      opaque behind the captured denoise trace, so one leg folds untraced (composition ONLY, it is
#      a different fold: edm_device cannot engage without the trace region) against a traced control.
# trimul_t1_wstream is dropped from the WS set: it is bxf-trimul's unmerged kernel and a landing
# ratio is never read off another row's branch-only lever (campaign rule 3).
set -u
L=/home/ttuser/bxf/ddev2-ditact/perf/bxf_ddev2/leg33.sh
IN3=9TH6_512,9TY2_512,9LLG_512
WS="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2"
APB="+apb_qkvg+apb_qkvf_bf16+apb_cat+pwa_heads"
DIT="+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
launch() { nohup setsid bash "$L" "$@" > /dev/null 2>&1 & }
# (a) bisect, one group a chip, all at the shipped sample shape
launch 0  p4base  "p4base:fast"                                            "$IN3" 5 def 2
launch 1  p4ws    "p4ws:fast:L=${WS}"                                      "$IN3" 5 def 2
launch 2  p4apb   "p4apb:fast:L=${APB}"                                    "$IN3" 5 def 2
launch 5  p4dit   "p4dit:fast:L=${DIT}"                                    "$IN3" 5 def 2
launch 11 p4w8    "p4w8:fast:L=+dit_w8"                                    "$IN3" 5 def 2
launch 12 p4b8sh  "p4b8sh:fast:L=+dit_bias8+dit_cond_sh8"                  "$IN3" 5 def 2
launch 13 p4h2    "p4h2:fast:L=+dit_cond_hifi2+dit_qkvf_h2"                "$IN3" 5 def 2
launch 24 p4sig   "p4sig:fast:L=+dit_sig_bf16+dit_sig_cons+dit_sdpa_rd"    "$IN3" 5 def 2
launch 26 p4lofi  "p4lofi:fast:L=+ws_b8_plain+triatt_lofi"                 "$IN3" 5 def 2
launch 31 p4hifi2 "p4hifi2:fast:L=+trimul_bres_hifi2+trimul_gin_hifi2+dit_hifi2" "$IN3" 5 def 2
# (b) sampler census at the width the bar is read on
launch 14 censoff "censoff:fast:notrace" 9TH6_512 16 16 1 --profile
launch 15 censon  "censon:fast"          9TH6_512 16 16 1 --profile
echo "pass4 launched $(date -u +%FT%TZ)"
