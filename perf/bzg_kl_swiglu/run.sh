#!/bin/bash
# Guarded runner for bzg-kl-swiglu on Galaxy .33 (chips 10, 13, 14, 15).
# Usage:
#   bash perf/bzg_kl_swiglu/run.sh stage
#   bash perf/bzg_kl_swiglu/run.sh probe <chip> <mode> [extra args...]
set -euo pipefail
row=bzg-kl-swiglu
root=/home/ttuser/bzg/$row
d=$HOME/.coworker
ssh33=$d/scripts/glx33.sh
mode=${1:?stage or probe or fold}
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
    git archive --format=tar.gz HEAD tt_bio perf/clocksample.py perf/bzg_kl_swiglu perf/bzg_astra \
        perf/bzg_precision perf/bzg_batch perf/spd \
        pyproject.toml perf/pfm_accuracy/set512.tsv perf/of3_4xpd/xmodel_ab.py \
        perf/other512/fold_ab_multi.py scripts/gpu_vs_tt/tt_baseline.py \
        perf/size512/fixtures/cfcb_512.{a3m,yaml} |
        "$ssh33" "mkdir -p $tree $root/out $root/metal-cache && tar -xzf - -C $tree"
    exit 0
fi

chip=${1:?chip id required}
shift
case "$chip" in
    10|13|14|15) ;;
    *) echo "ERROR: chip $chip not in bzg-kl-swiglu HOLDER (10,13,14,15)" >&2; exit 3 ;;
esac

# Campaign foreign-user guard check BEFORE every launch
g=$("$ssh33" "bash /home/ttuser/bzg/census/guard.sh") || {
    echo "FOREIGN USER ON .33: $g" >&2
    bash "$d/tg.sh" send "Foreign user detected on Galaxy .33 by bzg-kl-swiglu: $g. Stopped launch."
    bash "$d/tg.sh" ask "Foreign user on .33 ($g). Recommend holding idle until clear. Resume when?" --asker "$row"
    exit 91
}

if [[ $mode == probe ]]; then
    kind=${1:?probe kind}
    shift
    "$ssh33" "set -euo pipefail
export TT_VISIBLE_DEVICES=$chip TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2
export TT_METAL_CACHE=$root/metal-cache PATH=/home/ttuser/bzg/env/bin:\$PATH
cd $tree
flock /tmp/bzg-chip-$chip.lock taskset -c $chip,$((chip + 32)) timeout 900 python3 perf/bzg_kl_swiglu/probe.py $kind $*"
    exit $?
fi

echo "Unknown mode: $mode" >&2
exit 2
