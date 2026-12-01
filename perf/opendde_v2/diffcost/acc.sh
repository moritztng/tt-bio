#!/usr/bin/env bash
# Accuracy and regression of a diffcost tree against the shipping fix, BH qb2, one card, after an A/B run ends.
#   bash acc.sh TREE CARD [WAIT_FILE] [OWNER]   run from ~/conf/opendde-v2/diffcost; WAIT_FILE: start after it says
#   SPLIT-DONE ("" for none); OWNER: arbiter owner, default fleet-opendde-v2-diffcost (another name runs it beside split.sh)
# (1) 7zj4-assembly1 s42 opendde-v2 (OpenDDE v2), BH normal: bond rms by radius (grade.sh) and FoldBench lDDT, beside
#     diffprec's shipping arm x3/n (tree 767f2cd2d, same card 0). (2) 7wii-assembly1 s42, v1 OpenDDE and Protenix-v2,
#     top-ranked heavy-atom RMSD vs diffprec reg/<model>-fix (767f2cd2d s42); the seed floor is this tree's s42 vs s43.
set -u
T=$(readlink -f ${1:?tree}); C=${2:?card}; W=${3:-}; OWN=${4:-fleet-opendde-v2-diffcost}
cd $HOME/conf/opendde-v2/diffcost; K=$HOME/conf/opendde-v2; D=$K/diffprec
export TT_BIO=$K/ttbio-venv/bin/tt-bio; R=$T/perf/mol1_quality/run_tt.sh; FB=$HOME/mol1-quality/env/fb/bin/python
O=$PWD/acc-$(git -C $T rev-parse --short HEAD); mkdir -p $O; exec >> $O/acc.log 2>&1
. "$T/perf/opendde_v2/diffcost/cardok.sh"
[ -z "$W" ] || until grep -q SPLIT-DONE $W 2>/dev/null; do sleep 30; done
echo "$(date -u +%FT%TZ) tree $(git -C $T rev-parse --short HEAD) card $C booked $(python3 ~/spd/feed/book.py add $OWN $C 2700 --note 'opendde-v2-diffcost accuracy+regression')"
run() { # OUT MODEL CASE ARGS [SEEDS]
  mkdir -p $1; echo "{\"paired\":[{\"id\":\"$3\"}]}" > $1/cases.json; echo "$(date -u +%FT%TZ) RUN $1"
  PYTHONPATH=$T TT_BIO_LEASE_HOLDER=worker:$OWN bash $R --book $OWN --lock-wait 1800 --cases $1/cases.json --model $2 \
    --args "$4" $HOME/mol1-quality/inputs $1 "${5:-42}" $C || echo "rc=$? $1"
}
run $O/n opendde-v2 7zj4-assembly1 "--diffusion_samples 5 --checkpoint $K/drop/opendde_v2_rc_bf16.pt"
for m in opendde protenix-v2; do run $O/reg-$m $m 7wii-assembly1 "--diffusion_samples 5" "42 43"; done
python3 ~/spd/feed/book.py rm $OWN
bash $T/perf/opendde_v2/diffprec/grade.sh $O/n $D/x3/n
$FB -I $T/perf/opendde_v2/diffcost/bond_radial.py new=$O/n ship=$D/x3/n
# lddt.py caches graded CIFs by file name under lddt-work/<arm>, so the arm is named for the tree; OST is in fb's bin.
(cd $HOME/mol1-quality && PATH=$(dirname $FB):$PATH $FB $T/perf/opendde_v2/diffprec/lddt.py 7zj4-assembly1 dc-${O##*-}=$O/n)
for m in opendde protenix-v2; do echo "== reg $m new vs ship (767f2cd2d) s42"; $FB -I $T/perf/opendde_v2/diffprec/reg_struct.py $D/reg/$m-fix $O/reg-$m 42 43; done
for f in $(cd $O/n && find . -name '*_sample_*.cif' | sort); do cmp -s $O/n/$f $D/x3/n/$f && echo "same $f" || echo "diff $f"; done
echo "$(date -u +%FT%TZ) ACC-DONE"
