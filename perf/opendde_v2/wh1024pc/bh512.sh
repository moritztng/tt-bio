#!/usr/bin/env bash
# dit_z16 on Blackhole 512: timing and structure on one qb2 card, one tree (this branch), the lever set with and without
# dit_z16 (BH ignores dit_mask16). Books CARD as OWNER through the arbiter and holds the card flock only while it runs.
#   bash bh512.sh OUT CARD [OWNER]        run on qb2 from a clone of this branch, nohup'd; ends BH512-DONE in OUT/run.log
# (1) k512_9fm7 warm wall, arms fix z16 fix z16, 2 rounds each, AICLK sampled every second during the folds.
# (2) 7zj4-assembly1 s42, 5 samples, both arms, via diffprec/ab.sh; graded by diffprec/grade.sh and lddt.py at the end.
set -uo pipefail
O=$(readlink -f "${1:?out}"); C=${2:?card}; OWN=${3:-fleet-opendde-v2-wh1024pc}
T=$(cd "$(dirname "$0")/../../.." && pwd); K=$HOME/conf/opendde-v2; PY=$K/ttbio-venv/bin/python
B="python3 $HOME/spd/feed/book.py"; HARN=$HOME/.coworker/wt/opendde-v2-fair-tt/perf/mol1/fair/run.py
IN=$K/fair-tt/inputs; [ -f $IN/k512_9fm7.json ] || IN=$K/fairgpu/inputs/inputs
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
umask 077; mkdir -p "$O"; exec >> "$O/run.log" 2>&1
lev() { PYTHONPATH=$T $PY -c "import sys, tt_bio.opendde as o; print(','.join(sorted(o.BH_NORMAL_LEVERS - set(sys.argv[1:]))))" "$@"; }
declare -A LV=([z16]=$(lev) [fix]=$(lev dit_z16 dit_mask16))
echo "tree $(git -C "$T" rev-parse --short HEAD) card $C owner $OWN $(date -u +%FT%TZ)"
echo "z16 levers ${LV[z16]}"; echo "fix levers ${LV[fix]}"
while :; do
  read -r s e < <($B add $OWN "$C" 5400 --note "opendde-v2-wh1024pc BH 512 dit_z16 A/B")
  $B active "$C" --except $OWN > /dev/null 2>&1 || [ "$(date +%s)" -lt "$s" ] || break
  sleep 60
done
echo "window $(date -u -d @$s +%FT%TZ) - $(date -u -d @$e +%FT%TZ)"
( while :; do echo "$(date -u +%FT%TZ) $(cat "/sys/class/tenstorrent/tenstorrent!$C/tt_aiclk" 2>/dev/null)"; sleep 1; done ) >> "$O/aiclk.log" &
CLK=$!; trap 'kill $CLK 2>/dev/null' EXIT
L=$(readlink -f "$(ls $HOME/spd_*_card$C.lock $HOME/spd_*_chip$C.lock 2>/dev/null | head -1)")
fw=$(cat "/sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver" 2>/dev/null || echo unknown)
(
  flock -w 1800 9 || { echo "lock busy $L"; exit 75; }
  i=0
  for arm in fix z16 fix z16; do
    i=$((i+1)); n=$arm$i; echo "arm $n $(date -u +%FT%TZ)"
    (cd "$IN" && TT_BIO_LEVERS=${LV[$arm]} PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C \
      TT_BIO_LEASE_HOLDER=worker:$OWN timeout 3000 $PY "$HARN" --model opendde-v2 --input k512_9fm7.json --size 512 \
      --chips "$C" --part dev --firmware "$fw" --rounds 2 --out "$O/$n" --frozen-msa --checkpoint $K/drop/opendde_v2_rc_bf16.pt \
      --arm "wh1024pc-$arm" --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/$n.log" 2>&1 9>&-)
    echo "rc $? $n $(date -u +%FT%TZ)"
  done
) 9> "$L"
bash "$T/perf/opendde_v2/diffprec/ab.sh" "$O/s7zj4" "$C" $OWN 7zj4-assembly1 42 "fix=${LV[fix]}" "z16=${LV[z16]}"
$B rm $OWN
bash "$T/perf/opendde_v2/diffprec/grade.sh" "$O/s7zj4/fix" "$O/s7zj4/z16"
(cd $HOME/mol1-quality && env/fb/bin/python "$T/perf/opendde_v2/diffprec/lddt.py" 7zj4-assembly1 fix="$O/s7zj4/fix" z16="$O/s7zj4/z16")
echo "BH512-DONE $(date -u +%FT%TZ)"
