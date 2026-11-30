#!/bin/bash
# mkab.sh TAG SIZE BATCH BUDGET_S STALL_S CAP_S FIRST LAST ARM...  (run on the Galaxy box)
# Queue cells that time several arms on ONE chip, one fresh process after the other, so the arms share the chip, the
# minute and the host load. ARM is name=TREE_SHA[,ENV=VAL...]. Odd cells run the arms in the order given, even cells
# in reverse. Each arm is soak.py --no-b1 at width BATCH: one call that pays the program build, then warm calls
# until BUDGET_S. Output ~/spd/rfn-batchhang/out/<TAG>-<SIZE>b<BATCH>-<n>.<epoch>/<arm>/calls.jsonl; readab.py reads.
tag=$1 size=$2 b=$3 budget=$4 stall=$5 cap=$6 first=$7 last=$8; shift 8
R=$HOME/spd/rfn-batchhang; mkdir -p $R/stage $R/out
for n in $(seq $first $last); do
  arms=("$@"); [ $((n % 2)) = 0 ] && arms=($(printf '%s\n' "$@" | tac))
  cell=$tag-${size}b$b-$n; f=$R/stage/1-rfn-batchhang-$cell.sh
  { echo "# rfn-batchhang: RFD4 same-chip timing, $size tokens batch $b, arms ${arms[*]}"
    echo "# mem: 12"; echo "# cap: $(( cap * ${#arms[@]} ))"
    echo '[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1'
    echo "R=\$HOME/spd/rfn-batchhang; P=\$HOME/spd/bat-lever; O=\$R/out/$cell.\$(date +%s); mkdir -p \$O; echo \$CHIP > \$O/chip; r=0"
    for arm in "${arms[@]}"; do
      name=${arm%%=*}; rest=${arm#*=}; sha=${rest%%,*}; envs=; [ "$rest" != "$sha" ] && envs=$(echo "${rest#*,}" | tr , ' ')
      echo "T=\$R/trees/t$sha; o=\$O/$name; mkdir -p \$o"
      echo "TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $cap -- env $envs TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf bash \$R/soak_cell.sh \$o $stall -- python \$R/soak.py --spec \$R/inputs/pdl1-$size.yaml --weights nvidia/RFD4-Proteina --batch $b --no-b1 --budget-s $budget --out \$o"
      echo "a=\$?; echo \$a > \$o/rc; [ \$a = 0 ] || { r=\$a; echo \$r > \$O/rc; exit \$r; }"  # a hung or recalled chip times nothing more
    done
    echo "echo \$r > \$O/rc; exit \$r"; } > $f
  mv $f ~/spd/pool/queue/
done
