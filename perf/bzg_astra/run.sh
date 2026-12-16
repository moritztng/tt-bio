#!/bin/bash
# Called from the worktree on pc. Stage the commit first with "run.sh stage".
# "run.sh check 12" does no timing. Only use "run.sh time 12" in our timing window.
set -euo pipefail
row=bzg-astra-trunk
root=/home/ttuser/bzg/$row
d=$HOME/.coworker
ssh33=$d/scripts/glx33.sh
mode=${1:?stage, check, time, warm, fold, grade or probe}
chip=${2:-}
arm=${3:-b+xy}
shard=${4:-0}
[[ $shard =~ ^[012]$ ]] || exit 2
[[ $arm =~ ^(dram|default|b|xy|b\+x|b\+y|b\+xy|fg(_split8?)?_b(\+xy)?|[a-z0-9_]+_[ab]\+xy|triatt|transition|trimul_split|bmm_l1|t2_probe|t1_grid|t19_bmm|t19_t1|t19_t2|sdpa_opt|ws_opt)$ ]] || exit 2
# A full-box grant temporarily supersedes the individual HOLDER entries.
bzg=$d/state/bzg
release=$bzg/note-bzg-orchestrator-to-bzg-astra-trunk-resume.md
if grep -q '^# bzg-scale32-full holds the WHOLE' "$bzg/HOLDER" &&
   ! { [[ $release -nt $bzg/HOLDER ]] && grep -q 'box released, start your chips now' "$release"; }; then
    echo "Full-width window still reserved" >&2
    exit 3
fi
rev=$(git rev-parse HEAD)
tree=$root/$rev
if [[ $mode == stage ]]; then
    git archive --format=tar.gz HEAD tt_bio perf/clocksample.py perf/bzg_astra pyproject.toml perf/spd/bench.py perf/pfm_accuracy/set512.tsv \
        perf/of3_4xpd/xmodel_ab.py perf/other512/fold_ab_multi.py scripts/gpu_vs_tt/tt_baseline.py \
        perf/size512/fixtures/cfcb_512.{a3m,yaml} |
        "$ssh33" "mkdir -p $tree && tar -xzf - -C $tree"
    exit
fi
[[ $mode =~ ^(check|time|warm|fold|grade|probe)$ && $chip =~ ^([0-9]|[12][0-9]|3[01])$ ]] || exit 2
if ! awk -v chip="$chip" -v row="$row" '
    $2 == row && $1 ~ /^[0-9,-]+$/ {
        m = split($1, parts, ",")
        for (i = 1; i <= m; ++i) {
            n = split(parts[i], bounds, "-")
            if (n == 1 && bounds[1] + 0 == chip + 0) assigned = 1
            if (n == 2 && bounds[1] + 0 <= chip + 0 && chip + 0 <= bounds[2] + 0) assigned = 1
        }
    }
    END {exit !assigned}
' "$bzg/HOLDER"; then
    echo "Missing assignment for chip $chip" >&2
    exit 3
fi
"$ssh33" 'fuser /dev/tenstorrent/* 2>/dev/null | wc -w; who; tail -3 /mnt/tt-data/pod_lock/claim'
rc=0
"$ssh33" "cd $tree && bash perf/bzg_astra/remote.sh $mode $chip $arm $shard" | while IFS= read -r line; do
    echo "$line"
    if [[ $line =~ ^timing-lock\ (taken|released)\ ([0-9:]+) ]]; then
        printf '| %sZ | %s | %s chip %s | %s |\n' "${BASH_REMATCH[2]}" "$row" "$mode" "$chip" "${BASH_REMATCH[1]}" >> "$d/state/bzg/TIMING-QUEUE.md"
    fi
done || rc=$?
if [[ $rc == 91 ]]; then
    # A single alert for all four independent guards.
    if mkdir "$d/state/bzg/$row-foreign-$rev" 2>/dev/null; then
        bash "$d/tg.sh" send "Another user appeared on Galaxy .33. I stopped the Boltz-2 trunk experiment."
        bash "$d/tg.sh" ask "I recommend leaving Galaxy .33 idle. When may we resume the Boltz-2 trunk tests?" --asker "$row"
    fi
fi
exit "$rc"
