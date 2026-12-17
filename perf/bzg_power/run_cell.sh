#!/bin/bash
# bzg-power step 1: main65 cell (bzg-cell1 harness) on one chip with a 20 Hz power sampler beside it.
#   run_cell.sh NAME CHIP   (chip = UMD index; on .33 node == UMD for chips 0-15)
set -u
P=/home/ttuser/bzg/bzg-power
NAME=$1; CHIP=$2; shift 2
NODE=$(cd $P/tt-bio && /home/ttuser/bzg/env/bin/python -c "from tt_bio.runtime import umd_index_to_dev_node as f; print(f()[$CHIP])")
mkdir -p $P/out
/home/ttuser/bzg/env/bin/python $P/tt-bio/perf/bzg_power/powersample.py --nodes "$NODE" --hz 20 \
  --out $P/out/$NAME.power.tsv --stop-file $P/out/$NAME.stop --max-s 3000 &
SP=$!
echo "sampler pid $SP node $NODE" > $P/out/$NAME.sampler
bash $P/tt-bio/perf/bzg_cell1/run.sh "$NAME" "$CHIP" "$@"
rc=$?
touch $P/out/$NAME.stop; sleep 2; kill $SP 2>/dev/null
echo "cell rc=$rc $(date -u +%FT%TZ)" >> $P/out/$NAME.sampler
