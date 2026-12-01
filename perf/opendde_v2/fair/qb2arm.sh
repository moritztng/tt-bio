#!/bin/bash
# opendde-v2-fair-tt gated BH arm on qb2 p300c (D-ko-19: qb1's p150a is out). One chip, the box's other chips keep
# working; run.py --part $PART records their load. Measured code = conf/opendde-v2 at start (detached worktree MEAS),
# harness = this row's branch (WT). Jobs are model:input; the opendde v1 control brackets the OpenDDE v2 lines.
# The chip flock (~/spd_qb2_chip$C.lock, the box's shared convention) is held for the whole session, not per job,
# so no other row opens the card between the bracketed arms and spoils the timing. Jobs run with fd 9 closed so a
# stray child cannot keep the lock past the session.
# A job is model:input[@sha]: with @sha it measures that conf commit instead of conf/opendde-v2, so one session can
# alternate two trees on one chip (ABAB lever price). Off qb2 (qb1 p150a, relative prices only) pass PART=p150a; the
# chip lock is the host's own ~/spd_qbN_chipC.lock.
# usage: [PART=p150a] [WT=harness-clone] qb2arm.sh CARD OUT job...
C=$1 O=$2; shift 2; PART=${PART:-p300c}
LOCK_WAIT_S=${LOCK_WAIT_S:-3600}  # a caller queuing behind a long gate leg passes more
WT=${WT:-/home/ttuser/.coworker/wt/opendde-v2-fair-tt}  # harness checkout; any clone with a conf remote
K=/home/ttuser/conf/opendde-v2
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p "$O"; exec >> "$O/arm.log" 2>&1
L=$(readlink -f $(ls /home/ttuser/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
echo "lock $L wait $(date -u +%FT%TZ)"
flock -w $LOCK_WAIT_S 9 || { echo "lock busy after ${LOCK_WAIT_S}s, holders: $(fuser "$L" 2>&1 | tr -s ' '); abort $(date -u +%FT%TZ)"; exit 75; }
echo "lock held $(date -u +%FT%TZ)"
git -C $WT fetch -q conf
tree() {  # conf commit -> detached worktree $K/fair/meas-<sha>
  local s; s=$(git -C $WT rev-parse --short "$1") || return 1; MEAS=$K/fair/meas-$s
  [ -d "$MEAS" ] || git -C $WT worktree add -q --detach "$MEAS" "$s"
}
tree conf/opendde-v2 || exit 2
echo "start $(date -u +%FT%TZ) card $C part $PART default tree $(basename $MEAS) harness $(git -C $WT rev-parse --short HEAD)"
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
for j in "$@"; do
  m=${j%%:*} f=${j#*:}; t=conf/opendde-v2; [ "$f" != "${f%@*}" ] && { t=${f#*@}; f=${f%@*}; }
  tree "$t" || { echo "rc 2 $j: no commit $t"; continue; }
  sz=$(echo "$f" | sed -E 's/^[ku]([0-9]+)_.*/\1/')
  d=$K/fairgpu/inputs/inputs; [ "${f:0:1}" = u ] && d=$d/users
  ck=(); [ "$m" = opendde-v2 ] && ck=(--checkpoint $CK)
  [ "$m" = opendde-v2 ] && [ "${TIMING:-lockstep}" = stream ] && ck+=(--stream)  # D-ko-327; controls stay lockstep
  n=$m-$sz; i=1; while [ -e "$O/$n" ]; do i=$((i+1)); n=$m-$sz-$i; done
  echo "job $j tree $(basename $MEAS) $(date -u +%FT%TZ)"
  (cd "$d" && PYTHONPATH=$MEAS TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-fair-tt \
    timeout 10800 $PY $WT/perf/mol1/fair/run.py --model "$m" --input "$f" --size "$sz" --chips $C --part $PART \
    --firmware "$fw" --rounds 5 --out "$O/$n" --frozen-msa "${ck[@]}" --arm normal \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/$n.log" 2>&1 9>&-)
  echo "rc $? $j $(date -u +%FT%TZ)"
done
echo "end $(date -u +%FT%TZ)"
