#!/bin/bash
# bzg-powercap-160w on Galaxy .33: ABBA of the shipped cell (bzg-ship-cell tree, 16 folds per call) at the default
# 130 W per-chip TDP limit vs 160 W set at runtime (SMC 0x22, firmware RAM only, a chip reset restores 130 W).
# Two pairs per chip, arm order flipped between neighbouring chips so every time slot runs both arms. Each leg resets
# its chip, sets 160 W for a 160 leg, and checks the limit took. A telemetry probe every 30 s logs limit, power, clock,
# ASIC and GDDR temperature and the binding clock arbiter; a chip reaching ASIC 88 C or GDDR 87 C is restored to
# 130 W on the spot and its leg marked HOT. Run with setsid. Summary: read_abba.py $R/cell $R/out.
#   abba.sh CHIP FIRST_ARM(130|160)
set -u
R=/home/ttuser/bzg/bzg-powercap-160w
T=$R/tdpbuild/build/tdp
SHIP=/home/ttuser/bzg/bzg-ship-cell/ship/perf/bzg_cell1/run.sh
export PATH=/home/ttuser/bzg/env/bin:$PATH
C=$1; FIRST=$2; L=$R/out/abba_c$C.log; TL=$R/out/telem_c$C.tsv
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
mkdir -p $R/out $R/cell

probe() {  # probe LEG: telemetry every 30 s until killed; restores 130 W and marks HOT on a temperature trip
  while sleep 30; do
    s=$(timeout 60 $T $C telem 2>&1 | tail -1)
    echo -e "$(date -u +%FT%TZ)\t$1\t$s" >> "$TL"
    read -r a g <<< "$(echo "$s" | sed -nE 's/.*asic_c ([0-9.-]+) gddr_c ([0-9.-]+).*/\1 \2/p')"
    [ -n "${a:-}" ] || continue
    if awk -v a="$a" -v g="$g" 'BEGIN{exit !(a >= 88 || g >= 87)}'; then
      log "HOT $1 asic=$a gddr=$g: restoring 130 W"; timeout 60 $T $C restore >> "$L" 2>&1
      echo "$1 asic=$a gddr=$g" >> $R/out/HOT_c$C; return
    fi
  done
}

leg() {  # leg WATTS PAIR
  local w=$1 p=$2 name=tdp$1_c${C}_p$2 d=$R/cell/c$C lim rc M
  [ -e $R/STOPPED ] && return 3
  mkdir -p $d   # one metal cache per chip: both arms run the same kernels
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r $C >> "$L" 2>&1
  if [ $w = 160 ]; then [ -e $R/out/HOT_c$C ] && { log "skip $name: chip ran hot"; return 0; }
    lim=$(flock -w 600 /tmp/bzg-chip-$C.lock timeout 120 $T $C set 160 2>&1)
  else lim=$(flock -w 600 /tmp/bzg-chip-$C.lock timeout 120 $T $C get 2>&1); fi
  log "$name pre: $lim"
  echo "$lim" | grep -q "tdp_limit $w W" || { log "FAIL $name: limit is not $w W"; return 1; }
  probe $name & M=$!
  NO_RESET=1 BZG_DIR=$d DURATION_S=300 TIMING_LOCK_MODE=sh timeout 2700 bash $SHIP $name $C --width 16 >> "$L" 2>&1
  rc=$?; kill $M 2>/dev/null; wait $M 2>/dev/null
  log "$name rc=$rc post: $(timeout 60 $T $C telem 2>&1 | tail -1)"
  [ $rc = 3 ] || [ $rc = 4 ] && { log "STOP: guard refused or killed (rc=$rc)"; touch $R/STOPPED; }
  return 0
}

other=$([ $FIRST = 130 ] && echo 160 || echo 130)
log "start chip=$C order=$FIRST,$other,$other,$FIRST tree=$(cat /home/ttuser/bzg/bzg-ship-cell/TREE)"
leg $FIRST 1; leg $other 1; leg $other 2; leg $FIRST 2
env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r $C >> "$L" 2>&1
log "end; chip reset, limit now: $(timeout 60 $T $C get 2>&1 | tail -1)"
touch $R/out/abba_c$C.done
