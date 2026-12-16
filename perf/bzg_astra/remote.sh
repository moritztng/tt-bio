#!/bin/bash
# Run only via run.sh. Fail closed on missing claim, occupied chip or busy timing lock.
set -euo pipefail
mode=$1
chip=$2
arm=$3
root=/home/ttuser/bzg/bzg-astra-trunk
[[ $PWD == "$root/"* && $chip =~ ^1[2345]$ && $mode =~ ^(check|time|warm|fold|grade)$ ]] || exit 2
exec 9>"/tmp/bzg-chip-$chip.lock"
flock -n 9 || exit 4
if [[ $mode == time || $mode == fold ]]; then
    exec 8>/tmp/bzg-timing.lock
    flock -n 8 || exit 5
    echo "timing-lock taken $(date -u +%T) $(cat /proc/loadavg)"
    trap 'echo "timing-lock released $(date -u +%T) $(cat /proc/loadavg)"' EXIT
    (( $(cut -d. -f1 /proc/loadavg) < 10 )) || exit 6
fi
guard() {
    local claim=/mnt/tt-data/pod_lock/claim p wd logins
    logins=$(who) || return 1
    [[ -z $logins ]] || return 1
    for p in $(fuser /dev/tenstorrent/* 2>/dev/null); do
        wd=$(readlink "/proc/$p/cwd") || { [[ ! -d /proc/$p ]] && continue; return 1; }
        [[ $wd == /home/ttuser/bzg/* ]] || return 1
    done
    awk '/mthuening .*CLAIM host \.33/ {ours=1; next}
         ours && /\.33([^0-9]|$)|u13-33|(host|galaxy|glx)[ -]?33([^0-9]|$)|all (pod )?hosts|every host/ {ours=0}
         END {exit !ours}' "$claim"
}
command -v fuser >/dev/null
guard || exit 91
export TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_BIO_LEASE_HOLDER=worker:bzg-astra-trunk
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2
export TT_METAL_CACHE=$root/mcache/c$chip TT_BIO_CACHE=$root/cache BOLTZ_CACHE=$root/cache
export PYTHONPATH=$PWD
py=/home/ttuser/bzg/env/bin/python
node=$("$py" -c "from tt_bio.runtime import umd_index_to_dev_node; print(umd_index_to_dev_node()[$chip])")
[[ $node =~ ^[0-9]+$ && -c /dev/tenstorrent/$node ]] || exit 7
heartbeat=$(cat "/sys/class/tenstorrent/tenstorrent!$node/tt_heartbeat")
echo "chip=$chip node=$node heartbeat=$heartbeat mode=$mode $(date -u) load=$(cat /proc/loadavg)"
[[ $heartbeat =~ ^[0-9]+$ && $heartbeat != 4294967295 ]] || exit 8
if fuser "/dev/tenstorrent/$node" 2>/dev/null; then exit 9; fi
driver=perf/bzg_astra/placement.py
limit=480
if [[ $mode == warm || $mode == fold || $mode == grade ]]; then
    limit=1200
    export TMPDIR=$root/tmp/$chip
    mkdir -p "$TMPDIR" "$TT_BIO_CACHE"
    for file in boltz2_conf.ckpt boltz2_aff.ckpt mols .complete-mols mols.tar; do
        [[ -e $TT_BIO_CACHE/$file ]] || ln -sT "$root/../cache/$file" "$TT_BIO_CACHE/$file" || [[ -e $TT_BIO_CACHE/$file ]]
    done
fi
if [[ $mode == grade ]]; then
    shard=$4
    [[ $shard =~ ^[012]$ && $arm =~ ^[a-z0-9_+]+$ && $chip != 12 ]] || exit 2
    driver=perf/bzg_astra/grade_run.py
    out="$PWD/grade/$arm/shard-$shard-c$chip"
    echo "results=$out"
    opts=(--arm "$arm" --data "$root/spd-data" --out "$out" --shard "$shard")
elif [[ $mode == warm || $mode == fold ]]; then
    driver=perf/bzg_astra/fold.py
    repeat=1
    if [[ $mode == fold ]]; then repeat=6; fi
    out="$PWD/$mode-$chip-$(date -u +%H%M%S)/result.json"
    echo "results=$out"
    opts=(--arm "$arm" --tree "$PWD" --model boltz2 --target cfcb --size 512 --trace --steps 200 --samples 1 --recycles 3
          --label "$mode-$chip" --repeat "$repeat" --out "$out")
elif [[ $mode == check ]]; then
    opts=(--check-only --arms)
    case $chip in
        12) opts+=(a b);;
        13) opts+=(b+xy rows8_b+xy split_b+xy split8_b+xy split8_n8_b+xy split8_n8_mc_b+xy);;
        14) opts+=(b+xy split8_n8_mc_b+xy split4_n8_mc_b+xy fg_split8_n8_mc_b+xy);;
        15) opts+=(b+xy split8_n8_mc_b+xy split4_n8_mc_b+xy fg_split8_n8_mc_b+xy);;
    esac
else
    opts=(--arms b x y xy b+x b+y b+xy fg_b+xy fg_split_b+xy fg_split8_b+xy
          rows8_b+xy split_b+xy split8_b+xy split8_n8_b+xy split8_n8_mc_b+xy split4_n8_mc_b+xy fg_split8_n8_mc_b+xy)
fi
guard || exit 91
setsid timeout -k 15 "$limit" taskset -c "$chip,$((chip+32))" "$py" -u "$driver" "${opts[@]}" &
job=$!
stop_job() {
    kill -TERM -- "-$job" 2>/dev/null || true
    wait "$job" || true
}
trap 'stop_job; exit 10' HUP INT TERM
# Bound foreign-use detection even during JIT. Exit as soon as the child finishes.
last_check=$SECONDS
while kill -0 "$job" 2>/dev/null; do
    if (( SECONDS - last_check >= 540 )); then
        (set +o pipefail; fuser /dev/tenstorrent/* 2>/dev/null | wc -w; who; tail -3 /mnt/tt-data/pod_lock/claim) || { stop_job; exit 91; }
        last_check=$SECONDS
    fi
    if ! guard; then stop_job; exit 91; fi
    if [[ $mode == fold || $mode == time ]]; then
        echo "timing-load $(date -u +%T) $(cat /proc/loadavg)"
        if (( $(cut -d. -f1 /proc/loadavg) >= 10 )); then stop_job; exit 6; fi
    fi
    sleep 20 &
    timer=$!
    rc=0
    wait -n -p ended "$timer" "$job" || rc=$?
    if [[ $ended == "$job" ]]; then kill "$timer" 2>/dev/null || true; exit "$rc"; fi
done
wait "$job"
