# rfn-width: Wormhole width cells, the default width today against the width priced on T1's real DRAM share.
# mem: 24
# cap: 3000
# One arm at a time, each with its own .done, so a JapanFold recall (SIGINT) costs at most the arm it was in.
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
export TT_VISIBLE_DEVICES=$CHIP
R=$HOME/rfn/rfn-width; T=$R/trees/tTREESHA; C=$HOME/japanfold/cache
O=$R/out; mkdir -p $O
spec() { case $1 in 336) echo $T/perf/dsfix/fixtures/rfd4_S336.yaml ;; *) echo $R/inputs/pdl1-$1.yaml ;; esac; }

# What the two pricings pick on THIS chip, read from the device itself (cheap, once).
if [ ! -f $O/share.txt ]; then
  TREE=$T bash $R/run_cell.sh $CHIP $O/share_cell 300 -- \
    env TT_BIO_CACHE=$C BOLTZ_CACHE=$C HF_HOME=$C/huggingface python -c "
from tt_bio import tenstorrent as tt
from tt_bio.rfd4.engine import auto_width
from tt_bio.sample_chunks import resolve_sample_chunk_width as r
d = tt.get_device(); s = tt.t1_share_bytes(d)
print('arch', tt.arch_name(), 'dram', tt._dram_total_bytes(d), 'share', s,
      *(f'{n}:b{b}:{r(b, auto_width(n))}->{r(b, auto_width(n, s))}' for n, b in ((256, 16), (336, 8), (512, 4))))
" && cp $O/share_cell/harness.log $O/share.txt
fi

arm() {  # label size width designs batches cap
  local label=$1 size=$2 width=$3 designs=$4 nb=$5 cap=$6
  [ -f $O/$label.done ] && return 0
  [ -e $O/$label ] && mv $O/$label $O/$label.partial-$(date +%s)
  TREE=$T bash $R/run_cell.sh $CHIP $O/$label-cell $cap -- \
    env TT_BIO_CACHE=$C BOLTZ_CACHE=$C HF_HOME=$C/huggingface \
    python $T/perf/rfd4/fair/run.py --spec $(spec $size) --weights nvidia/RFD4-Proteina \
      --out $O/$label --part wh --shared-box --max-foreign-cores 60 --quiet-timeout 0 \
      --batch $designs --lane-width $width --batches $nb --max-attempts $nb
  local rc=$?
  [ $rc -eq 0 ] && touch $O/$label.done
  [ $rc -eq 130 ] && exit 130   # recalled: stop, the pool requeues and .done resumes
  return 0
}

# 512 is the cell that proves the rule still narrows where DRAM genuinely binds on a 12 GiB part.
arm s512_old_w2_a 512 2 4 2 900
arm s512_new_w4_a 512 4 4 2 900
arm s512_new_w4_b 512 4 4 2 900
arm s512_old_w2_b 512 2 4 2 900
# 336: does the Galaxy .33 w8 win (1.1017x) hold on a lend-pool Wormhole chip?
arm s336_old_w4_a 336 4 8 2 700
arm s336_new_w8_a 336 8 8 2 700
arm s336_new_w8_b 336 8 8 2 700
arm s336_old_w4_b 336 4 8 2 700

# Staged on .108 as ~/rfn/rfn-width/1-rfn-width-cells.sh with tTREESHA replaced by the tree's sha, then
# moved into ~/spd/pool/queue/ (prio 1, lend-pool terms of state/rfn/note-spd-galaxy-to-rfn-width-108.md).
