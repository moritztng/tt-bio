#!/bin/bash
# opendde-v2-wc-batch on qb2: stream.py (serial vs overlapped finish, back-to-back folds) on the first p300c chip whose
# flock (~/spd_qb2_chip$C.lock, the box convention) frees up. Waits, never preempts; the lock is held for the whole
# session so nothing opens the chip between blocks. Measured tree = conf commit SHA in a detached worktree.
# usage: qb2.sh SHA OUT SIZE...   (SIZE in 256 512 1024; one stream.py run per size, same chip)
S=$1 O=$2; shift 2
K=/home/ttuser/conf/opendde-v2; REPO=/home/ttuser/tt-bio-dev
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p "$O"; exec >> "$O/session.log" 2>&1
git -C $REPO fetch -q conf
T=$K/batch/tree-$S; [ -d "$T" ] || git -C $REPO worktree add -q --detach "$T" "$S" || { echo "no tree $S"; exit 2; }
echo "wait $(date -u +%FT%TZ) tree $S"
deadline=$(( $(date +%s) + ${LOCK_WAIT_S:-21600} ))
while :; do
  for c in 0 1 2 3; do
    exec 9> /home/ttuser/spd_qb2_chip$c.lock
    if flock -n 9; then C=$c; break 2; fi
    exec 9>&-
  done
  [ "$(date +%s)" -gt $deadline ] && { echo "no chip free by deadline $(date -u +%FT%TZ)"; exit 75; }
  sleep 30
done
echo "lock chip $C $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) fw $(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null)"
for sz in "$@"; do
  f=$(ls $K/fairgpu/inputs/inputs/k${sz}_*.json | head -1)
  echo "size $sz input $(basename $f) start $(date -u +%FT%TZ)"
  (cd $K/fairgpu/inputs/inputs && PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C \
     TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-batch timeout 10800 $PY $T/perf/opendde-v2/batch/stream.py \
     --model opendde-v2 --input "$f" --checkpoint $CK --out "$O/k$sz-c$C" ${STREAM_ARGS} 9>&-)
  echo "size $sz rc $? $(date -u +%FT%TZ)"
done
echo "DONE $(date -u +%FT%TZ)"
