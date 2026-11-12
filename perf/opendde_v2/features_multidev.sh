#!/bin/bash
# multi_device proof (row opendde-v2-features): four tier-A jobs folded fanned out over two chips (--devices A,B), then
# one by one on chip A alone. Data-parallel fan-out must not change a byte: every CIF and confidence JSON of the fan
# run must equal the solo run's. Both runs give each worker the same host threads (HT, default 8): the fan splits
# --host_threads over its workers, and a different thread count moves the host-side pLDDT reduction by up to 0.2
# (coordinates stay bit-identical; qb2 2026-11-12, cards 2/3, solo on 3 at 8 threads equals the fan byte for byte).
# Waits until the box's arbiter (~/spd/feed/book.py) gives both cards to OWNER.
#   usage: features_multidev.sh A B OWNER OUT TREE [HT]    (OUT/run.log, marker MD-EXIT rc; OUT/aiclk.log 1 Hz)
set -u
A=$1 B=$2 OWNER=$3 OUT=$4 TREE=$5 HT=${6:-8}
K=$HOME/conf/opendde-v2; PY=$K/ttbio-venv/bin/python
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz TT_BIO_LEASE_HOLDER=worker:opendde-v2-features PYTHONPATH=$TREE
mkdir -p $OUT/in; cd $OUT
log(){ echo "$(date -u +%FT%TZ) $*" >> run.log; }
mine(){ for c in $A $B; do [ "$(python3 ~/spd/feed/book.py active $c 2>/dev/null)" = "$OWNER" ] || return 1; done; }
for _ in $(seq 600); do mine && break; sleep 60; done
mine || { log "MD-EXIT 3 (never got cards $A,$B)"; exit 3; }
for j in msa_free dna ion ligand_ccd; do cp $K/quality/tierA/$j.json in/; done
( while :; do echo "$(date -u +%FT%TZ) $(cat /sys/class/tenstorrent/tenstorrent!$A/tt_aiclk 2>/dev/null) $(cat /sys/class/tenstorrent/tenstorrent!$B/tt_aiclk 2>/dev/null)"; sleep 1; done ) >> aiclk.log &
CLK=$!; trap "kill $CLK" EXIT
fold(){ timeout 3000 $PY -m tt_bio.main predict in --model opendde-v2 --checkpoint $K/drop/opendde_v2_rc_bf16.pt \
  --diffusion_samples 5 --seed 0 --single_sequence --devices "$1" --host_threads "$3" --out_dir "$2" > "$2.log" 2>&1; }
fold "$A,$B" fan $((2 * HT)); log "fan devices=$A,$B host_threads=$((2 * HT)) rc=$?"
mine || { log "MD-EXIT 4 (lost the cards before the solo run)"; exit 4; }
fold "$A" solo $HT; log "solo devices=$A host_threads=$HT rc=$?"
n=0 bad=0
while read -r f; do n=$((n+1)); cmp -s "fan/$f" "solo/$f" || { bad=$((bad+1)); log "DIFF $f"; }; done \
  < <(cd fan && find . -name '*.cif' -o -name '*confidence*.json' | sort)
log "compared $n files, $bad differ"
log "MD-EXIT $([ $n -ge 8 ] && [ $bad -eq 0 ] && echo 0 || echo 1)"
