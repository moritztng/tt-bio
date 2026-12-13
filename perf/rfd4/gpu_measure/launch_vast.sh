#!/bin/bash
# Detached vast.ai launcher for rfn-gpu-measure (H100 or B200).
# Uses the fleet's shared vast library (~/.coworker/scripts/vast/lib.sh) with $20 credit floor,
# live rsync every 60s, and guaranteed instance destruction + verification at end or cap.
#
# Usage:
#   bash launch_vast.sh h100 [cap_h] [query]
#   bash launch_vast.sh b200 [cap_h] [query]
set -u

PROFILE=${1:?usage: launch_vast.sh <h100|b200> [cap_h] [query]}
if [ "$PROFILE" = "h100" ]; then
  CAP_H=${2:-1.0}
  Q=${3:-'gpu_name=H100_SXM num_gpus=1 cuda_max_good>=13.0 disk_space>=120 reliability>=0.97 inet_down>=300 dph<=4.2'}
  MINW=600 MAXW=800
elif [ "$PROFILE" = "b200" ]; then
  CAP_H=${2:-2.0}
  Q=${3:-'gpu_name=B200 num_gpus=1 cuda_max_good>=13.0 disk_space>=120 reliability>=0.90 inet_down>=300 dph<=10.5'}
  MINW=950 MAXW=1050
else
  echo "Unknown profile: $PROFILE" >&2
  exit 1
fi

P=$(cd "$(dirname "$0")" && pwd)
S4=/home/moritz/.coworker/state/rfn/gpu-measure
OUT="$S4/$PROFILE"
mkdir -p "$OUT"
TRIEDF="$OUT/tried"
touch "$TRIEDF"

# Shared vast library configuration
SLUG="rfn-gpu-measure"
L="$PROFILE"
VAST_FLOOR_USD=20
VL_BY="perf/rfd4/gpu_measure/launch_vast.sh"
VL_ANY_HOSTING=1
. /home/moritz/.coworker/scripts/vast/lib.sh

log() { vl_log "$@"; }
destroy() { vl_destroy "$@"; }

CREDIT0=$(vl_credit)
MAXDPH=$(echo "$Q" | grep -oP 'dph<=\K[0-9.]+')
log "start profile=$PROFILE credit=\$$CREDIT0 cap=${CAP_H}h max_dph=\$${MAXDPH:-?} floor=\$$VAST_FLOOR_USD"

# Hard credit gate: never rent if credit < $25 or projected credit < $20
python3 -c "import sys; c=float('$CREDIT0'); sys.exit(0 if c >= 25.0 else 1)" || {
  log "REFUSED: credit \$$CREDIT0 < \$25 hard floor"
  echo "refused-credit" > "$OUT/SESSION-END"
  exit 4
}
vl_floor_ok "${MAXDPH:-3}" || {
  log "REFUSED: credit \$$CREDIT0 - ${CAP_H}h x \$${MAXDPH:-3}/h crosses \$${VAST_FLOOR_USD} floor"
  echo "refused-floor" > "$OUT/SESSION-END"
  exit 4
}

CIF=/home/moritz/.coworker/state/rfd4/inputs/5o45_cropped.cif.zst
[ -f "$CIF" ] || { log "MISSING input $CIF"; echo "missing-cif" > "$OUT/SESSION-END"; exit 2; }

for attempt in 1 2 3 4; do
  vl_pick "$L" "$Q" "$TRIEDF" 0 || { log "no untried offer matches: $Q"; break; }
  echo "$O" >> "$TRIEDF"
  vl_floor_ok "$ODPH" || { log "REFUSED at offer $O (\$$ODPH/h): crosses floor"; echo "refused-floor" > "$OUT/SESSION-END"; exit 4; }

  vl_rent nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04 140 || { log "offer $O create failed"; continue; }
  vl_ssh || { destroy "$I" "no ssh: intended_status=$(vl_state "$I")"; continue; }
  vl_power_ok "$MINW" "$MAXW" || { destroy "$I" "power limit ${W:-?} W outside $MINW-$MAXW"; continue; }

  # 5-second PyPI download speed gate (>= 5 MB/s) so we never burn rental time on a 200 KB/s link
  SPD=$(timeout 20 $S "curl -sL --max-time 6 -o /dev/null -w '%{speed_download}' https://files.pythonhosted.org/packages/source/s/scipy/scipy-1.15.0.tar.gz 2>/dev/null || echo 0" 2>/dev/null | cut -d. -f1)
  SPD=${SPD:-0}
  log "$I PyPI download speed: ${SPD} B/s"
  if [ "$SPD" -lt 5000000 ]; then
    destroy "$I" "download ${SPD} B/s < 5000000 B/s"
    continue
  fi

  echo "$S" > "$OUT/ssh"
  echo "$I $O $ODPH" > "$OUT/instance"
  R() { rsync -a -e "${S% root@*}" "$@"; }
  H="root@$HOST"

  $S 'mkdir -p /root/rfn_work /root/rfn_gpu' &&
    R "$P/run_sweep.py" "$P/setup_and_run.sh" "$CIF" "$H:/root/rfn_work/" || {
      destroy "$I" "push failed"
      continue
    }

  timeout 60 $S -f "cd /root/rfn_work && setsid nohup bash setup_and_run.sh $PROFILE $CAP_H > /root/rfn_gpu/master.log 2>&1 < /dev/null &" || {
    destroy "$I" "launch failed"
    continue
  }
  log "$I running setup_and_run.sh $PROFILE $CAP_H"

  END=""
  while :; do
    sleep 60
    R "$H:/root/rfn_gpu/" "$OUT/" 2>/dev/null || true
    st=$(timeout 30 $S 'ls /root/rfn_gpu/SWEEP-DONE 2>/dev/null' 2>/dev/null || true)
    [ -n "$st" ] && END=done
    fl=$(timeout 30 $S 'cat /root/rfn_gpu/SWEEP-FAILED 2>/dev/null' 2>/dev/null || true)
    [ -n "$fl" ] && END="FAILED ($fl)"
    [ -z "$END" ] && [ "$(vl_state "$I")" != "running" ] && END=stopped
    [ -z "$END" ] && [ $(( $(date +%s) - T0 )) -ge $(python3 -c "print(int($CAP_H*3600 - 180))") ] && END=cap
    [ -n "$END" ] && break
  done

  R "$H:/root/rfn_gpu/" "$OUT/" 2>/dev/null || true
  log "$I ended: $END"
  destroy "$I" "session end: $END"

  # Double-check zero rfn-gpu-measure instances remain
  LEFT=$($V show instances --raw 2>/dev/null | python3 -c 'import json,sys; print([x["id"] for x in json.load(sys.stdin) if "rfn-gpu-measure" in (x.get("label") or "")])' 2>/dev/null || echo "?")
  CREDIT1=$(vl_credit)
  SPENT=$(python3 -c "print(f'{float(\"$CREDIT0\") - float(\"$CREDIT1\"):.2f}')" 2>/dev/null || echo "?")
  log "credit \$$CREDIT0 -> \$$CREDIT1 (delta ~\$$SPENT); rfn-gpu-measure instances left: $LEFT"
  echo "$END" > "$OUT/SESSION-END"
  exit 0
done

log "SESSION-END no-offer-passed"
echo "no-offer" > "$OUT/SESSION-END"
exit 1
