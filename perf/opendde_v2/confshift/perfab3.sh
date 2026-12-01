#!/usr/bin/env bash
# opendde-v2-confshift: warm-fold perf A/B of the trunk/MSA/template pair residual sums with nearest-even rounding (rne_add.PAIR, t3tree dd4e2f8b4)
# (TT_BIO_PAIR_RNE_ADD=1) against the packer rounding (=0), ship levers, 512 then 256, ABAB, one qb2 chip under a book.py hold.
#   bash perfab3.sh CHIP OUTDIR        (tree: $TT_BIO_TREE, default qb2 t3tree)
# The fair harness records AICLK per round and discards rounds under 1200 MHz (clock_artifact).
set -uo pipefail
CH=${1:?chip}; OWN=fleet-opendde-v2-confshift-perf; K=$HOME/conf/opendde-v2; C=$K/confshift
T=${TT_BIO_TREE:-$C/t3tree}; PY=$K/ttbio-venv/bin/python
HARN=$HOME/.coworker/wt/opendde-v2-fair-tt/perf/mol1/fair/run.py; IN=$K/fairgpu/inputs/inputs
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
O=${2:?out}; mkdir -p "$O"; fw=$(cat "/sys/class/tenstorrent/tenstorrent!$CH/tt_fw_bundle_ver" 2>/dev/null || echo unknown)
python3 ~/spd/feed/book.py add $OWN "$CH" 3600 --now --note "opendde-v2-confshift pair-RNE perf A/B" >> "$O/arms.txt"
echo "tree $(git -C "$T" rev-parse --short HEAD) dirty=$(git -C "$T" status --short | wc -l) chip $CH fw $fw" > "$O/meta.txt"
exec 9> "$HOME/spd_qb2_chip$CH.lock"; flock -w 600 9 || { echo "flock held" >> "$O/arms.txt"; exit 3; }
( while :; do echo "$(date -u +%FT%TZ) $(cat "/sys/class/tenstorrent/tenstorrent!$CH/tt_aiclk" 2>/dev/null)"; sleep 1; done ) >> "$O/aiclk.log" &
CLK=$!; trap 'kill $CLK 2>/dev/null; python3 ~/spd/feed/book.py rm $OWN' EXIT
i=0
for spec in 512:k512_9fm7.json 256:k256_5sak.json; do
  size=${spec%%:*}; inp=${spec#*:}
  for arm in rne off rne off; do
    i=$((i+1)); n=s$size-$arm$i; echo "arm $n start $(date -u +%FT%TZ)" >> "$O/arms.txt"
    ex=(TT_BIO_PAIR_RNE_ADD=1); [ $arm = off ] && ex=(TT_BIO_PAIR_RNE_ADD=0)
    (cd "$IN" && env "${ex[@]}" PYTHONPATH="$T" TT_BIO_TREE="$T" TT_VISIBLE_DEVICES=$CH TT_BIO_LEASE_CARDS=$CH \
      TT_BIO_LEASE_HOLDER=worker:opendde-v2-confshift timeout 1500 $PY "$HARN" --model opendde-v2 --input "$inp" --size "$size" \
      --chips "$CH" --part dev --firmware "$fw" --rounds 2 --max-attempts 4 --out "$O/$n" --frozen-msa \
      --checkpoint $K/drop/opendde_v2_rc_bf16.pt --arm "confshift-$arm" \
      --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/$n.log" 2>&1 9>&-)
    echo "arm $n rc=$? end $(date -u +%FT%TZ)" >> "$O/arms.txt"
  done
done
echo PERFAB-DONE >> "$O/arms.txt"
