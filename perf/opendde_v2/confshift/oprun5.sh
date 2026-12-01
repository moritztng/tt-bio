#!/usr/bin/env bash
# qb2: per-op drift on the fix tree (headtree): ship levers, ship minus every trimul_* lever, levers off; blocks 0,12,24,47
# on the 48-block golden, then pf_op_error (float64 upstream op on the device's input). Names the op the ship trimul
# path pushes z outward in. Waits for run_kcs.sh (kcs7) to exit first.
set -uo pipefail
while pgrep -f run_kcs.sh > /dev/null; do sleep 20; done; sleep 40
K=$HOME/conf/opendde-v2; C=$K/confshift; T=$C/headtree; OUT=$C/ops5; CHIP=${1:-3}; OWNER=fleet-opendde-v2-confshift
G=$K/work/parity/trunkgold/distance_constraint/PairformerStack__pairformer_stack__call0.pt
mkdir -p $OUT; umask 077
python3 ~/spd/feed/book.py add "$OWNER" "$CHIP" 1500 --note "opendde-v2-confshift per-op drift, fix tree" > /dev/null
until python3 ~/spd/feed/book.py active "$CHIP" 2>/dev/null | tr ' ' '\n' | grep -qx "$OWNER"; do
  python3 ~/spd/feed/book.py add "$OWNER" "$CHIP" 1500 --note "opendde-v2-confshift per-op drift, fix tree" > /dev/null; sleep 60; done
exec 9> "$HOME/spd_qb2_chip$CHIP.lock"; flock -w 3600 9 || { echo "flock held"; exit 3; }
for arm in f_ship f_notmul f_off; do
  ex=(); case $arm in f_notmul) ex=(TT_BIO_LEVERS=adaln_mod,apb_ln,atom_k1,atom_l1,atom_mm16,conf_bins,dit_bpad,dit_chunk,dit_mask16,dit_mask_chain,dit_mm16,dit_mod16,dit_qbox,dit_qkv16,dit_qkvf,dit_sdpa,dit_sdpa32,dit_shoist,dit_z16,edm_device,inproj_split,msa_sample,opm_jd,pz_device,silu_f32,transition_b8,transition_ws,triatt_k1,triatt_ln,triatt_q10,triatt_tail,trunk_hifi3,ws_b8_plain,ws_l1acc,ws_l1dest,ws_psilu,ws_resid,ws_resid2);; f_off) ex=(TT_BIO_LEVERS=msa_sample);; esac
  ( while :; do echo "$(date -u +%T) $(cat /sys/class/tenstorrent/tenstorrent!$CHIP/tt_aiclk)"; sleep 1; done ) > $OUT/$arm.aiclk & clk=$!
  (cd $T && env "${ex[@]}" PYTHONPATH=$T TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:opendde-v2-confshift \
    timeout 1200 $K/ttbio-venv/bin/python perf/opendde_v2/pf_op_capture.py $K/drop/opendde_v2_rc_bf16.pt $G $OUT/$arm.pt 0,12,24,47 > $OUT/$arm.log 2>&1)
  echo "rc=$? $(date -u +%FT%TZ)" >> $OUT/$arm.log; kill $clk
done
python3 ~/spd/feed/book.py rm "$OWNER" 2>/dev/null; exec 9>&-
cd $K/ref
for arm in f_ship f_notmul f_off; do
  OPENDDE_ROOT_DIR=$PWD/root nice -n 10 timeout 3600 venv/bin/python -I $T/perf/opendde_v2/pf_op_error.py $K/drop/opendde_v2_rc_bf16.pt $OUT/$arm.pt --threads 8 --out $OUT/$arm.err.json > $OUT/$arm.err.log 2>&1
done
echo OPRUN5-DONE >> $OUT/done
