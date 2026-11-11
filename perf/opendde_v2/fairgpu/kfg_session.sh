#!/bin/bash
# One unattended datacenter B200 session for opendde-v2-fair-gpu (state/opendde-v2/PROTOCOL.md), run DETACHED
# on pc. Rents the first datacenter B200 offer that passes (ssh up, power limit in window, burn gate on the box), pushes
# the kfg harness, qb2 pushes the frozen inputs + drop + checkpoint, runs box_kfg.sh, pulls /root/kc/kfg every 3 min,
# wipes the weights and destroys the box at KFG-DONE/FAILED or the cap. Every rental gets GPU-CUSTODY.md lines.
#   usage: QB2=qb2:conf/opendde-v2/fairgpu kfg_session.sh <label> <cap_h> [query] [attempts]
# Derived from bc4_session.sh, which proved the vast mechanics on 2026-10-19 (two routes to the box, the tried-offer
# file on disk, the credit floor, destroy-on-cap).
set -u
L=${1:?usage: kfg_session.sh <label> <cap_h> [query] [attempts]} CAP_H=${2:?cap hours} NMAX=${4:-6}
# reliability>=0.97 was the only clause that rejected a live B200 on 2026-10-19 (offer 51577286, 0.995 passes but the
# market is thin enough that one filter empties it); 0.90 keeps the junk out without emptying the list.
Q=${3:-'gpu_name=B200 num_gpus=1 hosting_type=1 cuda_max_good>=13.2 inet_down>=200 reliability>=0.90 dph<=13 disk_space>=200'}
MINW=${MINW:-900} MAXW=${MAXW:-1300} SLUG=${SLUG:-opendde-v2-fair-gpu}
# Which script runs on the box. INPUTS=<dir> pushes an already-frozen inputs tree (state/mol1/inputs), so the box
# reuses those MSAs instead of searching again. QB2=user@host:dir moves bulk data box<->qb2 directly (pc's link
# cannot carry it): qb2's key is authorized on the box, qb2 pushes dir/inputs to /root/kc/qinputs, and every pull
# also copies the box's /root/kc/kfg (with CIFs) to qb2 dir/<label>/ref.
BOX=${BOX:-box_kfg.sh}
# the GPU the box times (BOXENV CUDA_VISIBLE_DEVICES, else 0); per-GPU nvidia-smi reads use it, not the last GPU
SMI_GPU=$(sed -n 's/.*CUDA_VISIBLE_DEVICES=\([0-9]*\).*/\1/p' <<< "${BOXENV:-}")
P=$(cd "$(dirname "$0")" && pwd); V=~/.vast-venv/bin/vastai; B=/home/moritz/.coworker/state/vast-budget
HOLD=/home/moritz/.coworker/state/vast-holder; S4=/home/moritz/.coworker/state/opendde-v2
K=$(cat ~/.config/vastai/vast_api_key); API=https://console.vast.ai/api/v0; FLOOR=${VAST_FLOOR_USD:-1}
OUT=$P/results/$L; mkdir -p "$OUT"
# Offers we have already paid for and lost live on disk, not in this process: a relaunch after a crash used to
# re-pick the offer it had just destroyed (2026-10-19, offer 50255941 twice, ~$2.8).
TRIEDF=$OUT/tried; touch "$TRIEDF"; TRIED=" $(tr '\n' ' ' < "$TRIEDF")"
# Offers that rented but never came up on ssh, fleet-wide (the 502559xx family, four times on 11-01).
TRIED="$TRIED$(tr '\n' ' ' < /home/moritz/.coworker/state/vast-bad-offers 2>/dev/null) "
log(){ echo "$(date -u +%FT%TZ) $*"; }
# A vast API blip returns an empty body; read as no credit it REFUSED and killed session mol1-b200-ref6r (11-01).
credit(){ local c n; for n in 1 2 3 4 5; do
  c=$(curl -s -H "Authorization: Bearer $K" "$API/users/current/" | python3 -c 'import json,sys;print(json.load(sys.stdin)["credit"])' 2>/dev/null)
  [ -n "$c" ] && { echo "$c"; return; }; sleep 20; done; echo 0; }
gone(){ curl -s -H "Authorization: Bearer $K" "$API/instances/?owner=me" | python3 -c 'import json,sys;print(len(json.load(sys.stdin)["instances"]))'; }
state(){ curl -s -H "Authorization: Bearer $K" "$API/instances/?owner=me" | python3 -c 'import json,sys
print(next((x.get("intended_status") or "" for x in json.load(sys.stdin)["instances"] if x["id"]==int(sys.argv[1])), "gone"))' $1; }
destroy(){ timeout 60 ${S:-false} "rm -rf /root/opendde-v2 /root/kc/qinputs /root/kc/kfg/ref" >/dev/null 2>&1
  curl -s -X DELETE -H "Authorization: Bearer $K" "$API/instances/$1/" >/dev/null; sleep 10
  local n; n=$(gone); log "DESTROYED $1 ($2); instances left: $n"; rm -f $HOLD/$1
  # The reaper only ever touches ids listed in OWNED, so an id that is gone must leave the list.
  sed -i "/^$1\$/d" $S4/gpu/OWNED 2>/dev/null
  echo "| $1 | ${O:-?} | $(date -u +%FT%TZ) destroyed ($2), instances left $n |" >> $S4/GPU-CUSTODY.md
  sed -i "s|^$1  $CAP_H  $SLUG$|#$1 DESTROYED $(date -u +%FT%TZ) ($2), confirmed instances=$n|" $B; }
# The vast CLI drops hosting_type from a query ("Unrecognized field", checked 2026-11-11) and returns community
# offers too, so the secure-cloud rule the embargo requires is enforced here, on the offer itself.
next_offer(){ $V search offers "$Q" -o dph --raw 2>/dev/null | python3 -c 'import json,sys
t=sys.argv[1].split()
print(next((str(o["id"]) for o in json.load(sys.stdin) if o.get("hosting_type")==1 and str(o["id"]) not in t), ""))' "$TRIED"; }

# qb2 -> box: vast's ssh proxy authenticates against keys ATTACHED to the instance, so a line appended to the box's
# authorized_keys alone was refused (session mol1-b200-ref1, 2026-11-01: gate passed, inputs never arrived, $5 spent).
# Attach through the API, append as well for the direct port, and prove qb2 gets in before the box is launched.
qb2_key(){ local k; k=$($Q2 'cat ~/.ssh/id_ed25519.pub') || return 1
  $V attach ssh $I "$k" >/dev/null 2>&1; echo "$k" | timeout 30 $S 'cat >> /root/.ssh/authorized_keys' || return 1
  for _ in 1 2 3 4 5 6; do timeout 60 $Q2 "${S% root@*} $H true" >/dev/null 2>&1 && return 0; sleep 30; done
  log "$I: qb2 cannot ssh to the box"; return 1; }
R(){ timeout 600 rsync -a --exclude '*.cif' --exclude 'ref/*/' --exclude 'quality/arms/' -e "${S% root@*}" "$@"; }
# A fresh box's sshd can drop the connection right after the first login answered (mol1-b200-ref9, 11-01: the push
# died on "Connection reset" 40 s after boot and the only B200 offer went on the tried list), so the push retries.
push(){ local n; for n in 1 2 3 4; do R "$@" && return 0; sleep 20; done; return 1; }
# Pull every 3 minutes until PVO-DONE/FAILED/stopped/cap, then destroy. CIFs stay on the box: the speed arms'
# structures are not evidence, and on 2026-10-31 pc's ~25 KB/s link hung one pull on 279 MB of them for 35 minutes,
# which froze this loop (no DONE check, no cap) while the box kept billing.
QB2=${QB2:-}; Q2="ssh -o BatchMode=yes -o ConnectTimeout=15 ${QB2%%:*}"
offload(){ [ -z "$QB2" ] && return 0
  timeout 1800 $Q2 "mkdir -p ${QB2#*:}/$L && rsync -a -e '${S% root@*}' $H:/root/kc/kfg ${QB2#*:}/$L/" 2>/dev/null; }
watch(){
END=""
while :; do
  sleep 180
  R $H:/root/kc/kfg/ $OUT/kfg/ 2>/dev/null; R $H:'/root/kc/*.log' $OUT/ 2>/dev/null; offload
  st=$(timeout 30 $S 'ls /root/kc/kfg/KFG-DONE' 2>/dev/null)
  [ -n "$st" ] && END=done
  # box_pvo.sh writes PVO-FAILED when the gate trips or no arm produced a warm batch. Name it, so a
  # session that measured nothing never reads as "done" in this log (session 1, 2026-10-21).
  f=$(timeout 30 $S 'cat /root/kc/kfg/KFG-FAILED 2>/dev/null' 2>/dev/null)
  [ -n "$f" ] && END="FAILED ($f)"
  [ -z "$st" ] && [ "$(state $I)" != running ] && END=stopped
  [ $(( $(date +%s) - T0 )) -ge $(python3 -c "print(int($CAP_H*3600-420))") ] && END=${END:-cap}
  [ -n "$END" ] && break
done
R $H:/root/kc/kfg/ $OUT/kfg/ 2>/dev/null; R $H:'/root/kc/*.log' $OUT/ 2>/dev/null; offload
log "$I ended: $END"
destroy $I "session end: $END"
# A card that fails qualification is the host's fault, not the session's: blacklist the offer and rent the next
# one. Session 3 ended on its burn failure with four attempts and 11 h of cap unused.
case "$END" in "FAILED (burn gate"*|"FAILED (driver"*)
  echo "$O" >> /home/moritz/.coworker/state/vast-bad-offers; mv $OUT/kfg $OUT/kfg-failed-$I
  log "offer $O blacklisted, trying the next"; return 1;; esac
log "credit \$$(credit) at end"; echo "$END" > $OUT/SESSION-END; exit 0
}
# RESUME=1 re-attaches to the box this label already rents (a watcher that died or was stopped), without renting.
if [ -n "${RESUME:-}" ]; then
  read -r I O < $OUT/instance; S=$(cat $OUT/ssh); H=${S##* }
  T0=$($V show instance $I --raw | python3 -c 'import json,sys;print(int(json.load(sys.stdin)["start_date"]))')
  # The guard keys ownership on this pid. Without the rewrite the holder still names the replaced watcher,
  # and vast_guard.sh stopped both 11-01 reference boxes mid-run the first time no worker turn was alive.
  mkdir -p $HOLD; echo $$ > $HOLD/$I
  log "resumed watching $I (started $(date -u -d @$T0 +%FT%TZ))"; watch
fi

MAXDPH=$(echo "$Q" | grep -oP 'dph<=\K[0-9.]+'); C=$(credit)
python3 -c "import sys; sys.exit(0 if $C - $CAP_H * ${MAXDPH:-1} >= $FLOOR else 1)" ||
  { log "REFUSED: credit \$$C - $CAP_H h x \$${MAXDPH:-1}/h would cross the \$$FLOOR floor"; exit 4; }
log "credit \$$C at start, cap $CAP_H h"

# Host 447869 (the one secure B200 host) hands out /root/.ssh with ownership or modes sshd StrictModes refuses
# ("bad ownership or modes for file /root/.ssh/authorized_keys", results/kfg-b200-r1-2x-sshfail/nossh-60257412.log), so
# every B200 session there died "no ssh". Repair it from inside the box for the first 10 min, and relax
# StrictModes if the chown cannot take (user-namespace remap).
SSHFIX='(for i in $(seq 120); do chown root:root /root /root/.ssh /root/.ssh/authorized_keys; chmod go-w /root; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; sleep 5; done) >/dev/null 2>&1 & grep -q "^StrictModes no" /etc/ssh/sshd_config || { echo "StrictModes no" >> /etc/ssh/sshd_config; pkill -HUP -x sshd; } 2>/dev/null; true'
for _ in $(seq $NMAX); do
  O=$(next_offer); [ -z "$O" ] && { log "no untried offer matches: $Q"; break; }
  TRIED="$TRIED$O "; echo "$O" >> "$TRIEDF"
  C=$(credit); python3 -c "import sys; sys.exit(0 if $C - $CAP_H * ${MAXDPH:-1} >= $FLOOR else 1)" ||
    { log "REFUSED at offer $O: credit \$$C would cross the \$$FLOOR floor"; exit 4; }
  # the ledger is shared by concurrent sessions: edit this session's own line, never "the last line"
  mine="-  $CAP_H  $SLUG  # $L creating on offer $O"; echo "$mine" >> $B
  I=$($V create instance $O --image nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04 --disk ${DISK:-200} --ssh --direct --onstart-cmd "$SSHFIX" --label $SLUG-$L --raw 2>&1 | grep -oP "new_contract['\"]:\s*\K[0-9]+")
  [ -z "$I" ] && { sed -i "\|^$mine\$|d" $B; log "offer $O: create failed"; continue; }
  mkdir -p $HOLD; echo $$ > $HOLD/$I; sed -i "s|^$mine\$|$I  $CAP_H  $SLUG|" $B
  # Arm the reaper in the same breath as the rental. Session 4 was armed by hand after launch, which is a
  # window in which a killed session leaves a $8.61/h box running with no owner and no timer.
  mkdir -p $S4/gpu; echo "$I" >> $S4/gpu/OWNED
  python3 -c "print(int($(date +%s) + $CAP_H*3600 + 1500))" > $S4/gpu/KEEP-UNTIL
  echo "# ^ $SLUG $L offer $O created $(date -u +%FT%TZ) by ~/conf/opendde-v2/tools/fairgpu/kfg_session.sh" >> $B
  T0=$(date +%s); log "created $I on offer $O"; S=""
  echo "| $I | $O | $(date -u +%FT%TZ) created, $($V show instance $I --raw 2>/dev/null | python3 -c 'import json,sys;x=json.load(sys.stdin);print(x.get("host_id"),x.get("geolocation"),"hosting_type",x.get("hosting_type"))' 2>/dev/null) |" >> $S4/GPU-CUSTODY.md
  # 60148997 sat 12 min "running" without ever answering ssh (11-11). But on host 447869 a sound box spends ~4 min
  # building the image and accepts the key ~2 min after reaching running (60250862, 11-11), so a clock started at
  # creation killed good boxes. SSH_WAIT counts from the first poll that sees running; BOOT_WAIT caps the build.
  TR=""
  while [ $(( $(date +%s) - T0 )) -lt ${BOOT_WAIT:-900} ] && { [ -z "$TR" ] || [ $(( $(date +%s) - TR )) -lt ${SSH_WAIT:-300} ]; }; do
    [ $(( $(date +%s) - T0 )) -ge 120 ] && [ "$(state $I)" != running ] && break
    # Two routes to the same box: the host's own open port, and vast's proxy. On 2026-10-19 a box that never
    # answered on the direct port cost two rentals, so try both every poll and take whichever answers.
    ROUTES=$($V show instance $I --raw 2>/dev/null | python3 -c 'import json,sys
x=json.load(sys.stdin)
if x.get("actual_status")=="running":
    p=(x.get("ports") or {}).get("22/tcp")
    ip=(x.get("public_ipaddr") or "").strip()
    if p and ip: print(p[0]["HostPort"], ip)
    if x.get("ssh_host") and x.get("ssh_port"): print(x["ssh_port"], x["ssh_host"])' 2>/dev/null)
    [ -n "$ROUTES" ] && [ -z "$TR" ] && TR=$(date +%s)
    while read -r PORT HOST; do
      [ -z "${PORT:-}" ] && continue
      S="ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -p $PORT root@$HOST"
      timeout 30 $S true >/dev/null 2>&1 && break; S=""
    done <<< "$ROUTES"
    [ -n "$S" ] && break
    sleep 30
  done
  # Three boxes on host 447869 died here with nothing on record (11-11). Keep one verbose attempt per route and the
  # box's own log, so the next death says whether it was the key, the port or the image.
  if [ -z "$S" ]; then
    { echo "== $I routes: ${ROUTES:-none}"
      while read -r PORT HOST; do [ -z "${PORT:-}" ] && continue; echo "== ssh -v -p $PORT root@$HOST"
        timeout 40 ssh -v -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -p $PORT root@$HOST true 2>&1 | tail -25
      done <<< "${ROUTES:-}"
      echo "== vastai logs $I"; timeout 60 $V logs $I --tail 30 2>&1; } > $OUT/nossh-$I.log 2>&1
    destroy $I "no ssh: intended_status=$(state $I), see nossh-$I.log"; continue; fi
  W=$(timeout 30 $S "nvidia-smi -i ${SMI_GPU:-0} --query-gpu=power.limit --format=csv,noheader,nounits" 2>/dev/null | head -1 | cut -d. -f1)
  log "$I up at $HOST:$PORT, power limit ${W:-?} W"
  # Some hosts set a lower limit than the board allows. Raising it is free if the container may (session 2 lost six
  # boxes at 133-370 W without asking); a host that refuses stays out.
  if [ "${W:-0}" -lt "$MINW" ]; then
    timeout 30 $S "nvidia-smi -pl $MINW" >/dev/null 2>&1
    W2=$(timeout 30 $S "nvidia-smi -i ${SMI_GPU:-0} --query-gpu=power.limit --format=csv,noheader,nounits" 2>/dev/null | head -1 | cut -d. -f1)
    [ "${W2:-0}" != "${W:-0}" ] && { log "$I power limit raised ${W:-?} -> ${W2:-?} W"; W=$W2; }
  fi
  [ "${W:-0}" -ge "$MINW" ] && [ "${W:-0}" -le "$MAXW" ] || { destroy $I "power limit ${W:-?} W outside $MINW-$MAXW"; continue; }
  echo "$S" > $OUT/ssh; echo "$I $O" > $OUT/instance
  H=root@$HOST
  $S 'mkdir -p /root/kc' &&
    push $P/kfg_fold.py $P/burn_gate.py $P/$BOX ${EXTRA_FILES:-} $H:/root/kc/ &&
    { [ -z "${INPUTS:-}" ] || R "$INPUTS/" $H:/root/kc/inputs/; } &&
    # RFD4's target is a .cif, which R() excludes (it keeps pvo-accuracy's reference structures off the box),
    # so the RFD4 input tree gets its own push.
    { [ -z "${RFD4IN:-}" ] || timeout 600 rsync -a -e "${S% root@*}" "$RFD4IN/" $H:/root/kc/rfd4in/; } &&
    { [ -z "${ACCIN:-}" ] || R "$ACCIN/" $H:/root/kc/acc/; } &&
    echo "$I $O" | timeout 30 $S 'cat > /root/kc/instance' &&
    { [ -z "$QB2" ] || { qb2_key && { $Q2 "rsync -a -e '${S% root@*}' ${QB2#*:}/inputs/ $H:/root/kc/qinputs/ && ${S% root@*} $H touch /root/kc/QINPUTS-DONE" \
        > $OUT/qinputs.log 2>&1 & }; }; } ||
    { destroy $I "push failed"; continue; }
  # BOXENV carries the box script's knobs across ssh (CELLS, FINAL_WARM, CUDA_VISIBLE_DEVICES). An env var
  # set around this script never reaches the remote shell, so without it a CELLS list silently ran the default.
  timeout 60 $S -f "cd /root/kc && setsid nohup env KFG_SESSION=$L ${BOXENV:-} bash $BOX $CAP_H > box_kfg.log 2>&1 < /dev/null &" ||
    { destroy $I "launch failed"; continue; }
  log "$I running $BOX"
  watch || continue
done
log "SESSION-END no-offer-passed"; echo no-offer > $OUT/SESSION-END
