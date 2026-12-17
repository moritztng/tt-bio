#!/bin/bash
# Guarded runner for bzg-trunk-pass2 on Galaxy .33 (chips 1, 5, 6, 7, 13, 15).
# Usage:
#   bash perf/bzg_trunk_pass2/run.sh stage [prev_rev]
#   bash perf/bzg_trunk_pass2/run.sh ablate <chip> <tag> [extra args...]
set -euo pipefail
row=bzg-trunk-pass2
root=/home/ttuser/bzg/$row
d=$HOME/.coworker
ssh33=$d/scripts/glx33.sh
mode=${1:?stage or ablate}
shift
rev=$(git rev-parse HEAD)
tree=$root/$rev

if [[ $mode == stage ]]; then
    prev=${1:-}
    if [[ -n $prev ]]; then
        mapfile -t chg < <(git diff --name-only "$prev" HEAD -- tt_bio perf scripts)
        if [[ ${#chg[@]} -gt 0 ]]; then
            git archive --format=tar.gz HEAD "${chg[@]}" |
                "$ssh33" "rm -rf $tree && cp -a $root/$prev $tree && tar -xzf - -C $tree"
            exit 0
        fi
    fi
    git archive --format=tar.gz HEAD tt_bio tests/test_precision_levers.py perf/clocksample.py \
        perf/bzg_trunk_pass2 perf/bzg_precision perf/bzg_batch perf/spd \
        pyproject.toml perf/pfm_accuracy/set512.tsv perf/of3_4xpd/xmodel_ab.py \
        perf/other512/fold_ab_multi.py scripts/gpu_vs_tt/tt_baseline.py \
        perf/size512/fixtures/cfcb_512.{a3m,yaml} |
        "$ssh33" "mkdir -p $tree $root/out $root/metal-cache && tar -xzf - -C $tree"
    echo "$rev"
    exit 0
fi

chip=${1:?chip id required}
shift
case "$chip" in
    1|5|6|7|13|15) ;;
    *) echo "ERROR: chip $chip not in bzg-trunk-pass2 HOLDER (1,5,6,7,13,15)" >&2; exit 3 ;;
esac

# Campaign foreign-user guard check BEFORE every launch
g=$("$ssh33" "bash /home/ttuser/bzg/census/guard.sh") || {
    echo "GUARD TRIPPED ON .33: $g" >&2
    exit 91
}

if [[ $mode == ablate ]]; then
    tag=${1:?output tag}
    shift
    "$ssh33" "set -euo pipefail
export TT_VISIBLE_DEVICES=$chip TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2
export TT_METAL_CACHE=$root/metal-cache PATH=/home/ttuser/bzg/env/bin:\$PATH
cd $tree
flock /tmp/bzg-chip-$chip.lock taskset -c $chip,$((chip + 32)) timeout 5400 \
  python3 perf/bzg_trunk_pass2/ablate_b8.py --out $root/out/$tag.json $*"
    exit $?
fi

if [[ $mode == py ]]; then
    script=${1:?script name under perf/bzg_trunk_pass2}
    tag=${2:?output tag}
    shift 2
    "$ssh33" "set -euo pipefail
export TT_VISIBLE_DEVICES=$chip TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2
export TT_METAL_CACHE=$root/metal-cache PATH=/home/ttuser/bzg/env/bin:\$PATH
cd $tree
flock /tmp/bzg-chip-$chip.lock taskset -c $chip,$((chip + 32)) timeout 5400 \
  python3 perf/bzg_trunk_pass2/$script --out $root/out/$tag.json $*"
    exit $?
fi

echo "Unknown mode: $mode" >&2
exit 2
