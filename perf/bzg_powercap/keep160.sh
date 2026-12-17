#!/bin/bash
# Hold the 160 W per-chip TDP limit on every healthy .33 chip (Moritz approved, ask 59700; the 160 W ABBA gave
# -0.18 s/fold with identical digests). The limit lives in firmware RAM and any `tt-smi -r` drops it back to the
# 130 W default, so this re-applies it within one round (~20 s) of a reset, normally before a cell's bring-up ends.
# Never sets more than 160 W. A chip reaching ASIC 88 C or GDDR 87 C (limits 90 / 89 C) goes back to 130 W and stays
# there (keep/HOT_<node>, delete by hand to retry). On foreign use (census guard) or keep/STOP: every chip back to
# 130 W, then exit. Every set, restore and trip is logged with its time in keep/keep.tsv, so any leg can be labelled.
# Chips are /dev/tenstorrent NODES (what tdp takes), not UMD ids: on .33 UMD 16-23 = nodes 24-31, UMD 24-27 =
# nodes 16-19. Skipped: nodes 5 8 9 12 16 18 (UMD 5 quarantined, 8-9 dead, 12/26 fail bring-up, 24 wedged).
# Run with setsid nohup; one instance (keep/pid).
set -u
R=/home/ttuser/bzg/bzg-powercap-160w
T=$R/tdpbuild/build/tdp
G=/home/ttuser/bzg/census/guard.sh
K=$R/keep
W=160
SKIP=" ${KEEP_SKIP:-5 8 9 12 16 18} "
mkdir -p $K
log() { echo -e "$(date -u +%FT%TZ)\t$*" >> $K/keep.tsv; }
tdp() { flock -w 10 /tmp/bzg-reset.lock timeout 30 $T "$@" 2>&1 | tail -1; }  # never during a tt-smi -r
nodes() { for n in $(seq 0 31); do case "$SKIP" in *" $n "*) ;; *) echo $n ;; esac; done; }
restore_all() {
  for n in $(nodes); do log "$n\trestore\t$(tdp $n restore)"; done
  log "all\tstopped\t$1"; rm -f $K/pid
}

if [ -e $K/pid ] && kill -0 "$(cat $K/pid)" 2>/dev/null; then echo "already running: $(cat $K/pid)"; exit 0; fi
echo $$ > $K/pid
log "all\tstart\tpid $$ limit $W W skip nodes${SKIP% }"
declare -A fails retry
while :; do
  [ -e $K/STOP ] && { restore_all "STOP file"; exit 0; }
  g=$(bash $G) || { echo "$(date -u +%FT%TZ) $g" > $K/ALERT; restore_all "guard: ${g:0:200}"; exit 4; }
  now=$(date +%s)
  for n in $(nodes); do
    [ "${retry[$n]:-0}" -gt "$now" ] && continue
    s=$(tdp $n telem)
    read -r lim a gd <<< "$(echo "$s" | sed -nE 's/.*tdp_limit ([0-9]+) .*asic_c ([0-9.-]+) gddr_c ([0-9.-]+).*/\1 \2 \3/p')"
    if [ -z "${lim:-}" ]; then  # unreadable: three strikes, then leave the chip alone for 30 min
      fails[$n]=$(( ${fails[$n]:-0} + 1 ))
      [ ${fails[$n]} -ge 3 ] && { retry[$n]=$((now + 1800)); fails[$n]=0; log "$n\tbackoff\t${s:0:160}"; }
      continue
    fi
    fails[$n]=0
    if [ -e $K/HOT_$n ]; then
      [ "$lim" != 130 ] && log "$n\trestore-hot\t$(tdp $n restore)"
    elif awk -v a="$a" -v g="$gd" 'BEGIN{exit !(a >= 88 || g >= 87)}'; then
      echo "$(date -u +%FT%TZ) asic=$a gddr=$gd" > $K/HOT_$n
      log "$n\tHOT\tasic=$a gddr=$gd -> $(tdp $n restore)"
    elif [ "$lim" != $W ]; then
      log "$n\tset\twas $lim W -> $(tdp $n set $W)"
    fi
  done
  sleep 15
done
