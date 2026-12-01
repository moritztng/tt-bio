#!/bin/bash
# opendde-v2-wc-batch on qb2: stream.py (serial vs overlapped finish, back-to-back folds) on p300c chip C, booked through
# the box arbiter (~/spd/feed/book.py) so feed jobs and other rows see the window; re-books once a minute while it
# waits (the start only moves earlier), then holds the chip flock for the whole session and drops the booking at the end.
# Measured tree = conf commit SHA in a detached worktree.
# usage: qb2.sh SHA OUT CHIP SECONDS SIZE...   (SIZE in 256 512 1024; one stream.py run per size)
S=$1 O=$2 C=$3 SECS=$4; shift 4
K=/home/ttuser/conf/opendde-v2; REPO=/home/ttuser/tt-bio-dev
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p "$O"; exec >> "$O/session.log" 2>&1
git -C $REPO fetch -q conf
T=$K/batch/tree-$S; [ -d "$T" ] || git -C $REPO worktree add -q --detach "$T" "$S" || { echo "no tree $S"; exit 2; }
BOOK="python3 /home/ttuser/spd/feed/book.py"; OWNER=fleet-opendde-v2-wc-batch
trap '$BOOK rm $OWNER >/dev/null' EXIT
while :; do
  read -r start end < <($BOOK add $OWNER $C $SECS --note "wc-batch overlap A/B $*")
  [ -z "$start" ] && { echo "booking failed $(date -u +%FT%TZ)"; exit 75; }
  [ "$(date +%s)" -ge "$start" ] && break
  echo "booked chip $C $(date -u -d @$start +%TZ)-$(date -u -d @$end +%TZ), waiting"; sleep 60
done
exec 9> /home/ttuser/spd_qb2_chip$C.lock
flock -w 1800 9 || { echo "chip $C flock still held at window start: $(fuser /home/ttuser/spd_qb2_chip$C.lock 2>&1)"; exit 75; }
echo "lock chip $C $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) fw $(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null)"
for sz in "$@"; do
  f=$(ls $K/fairgpu/inputs/inputs/k${sz}_*.json | head -1)
  echo "size $sz input $(basename $f) start $(date -u +%FT%TZ)"
  (cd $K/fairgpu/inputs/inputs && PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C \
     TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-batch timeout 10800 $PY $T/perf/opendde_v2/batch/stream.py \
     --model opendde-v2 --input "$f" --checkpoint $CK --out "$O/k$sz-c$C" ${STREAM_ARGS} 9>&-)
  echo "size $sz rc $? $(date -u +%FT%TZ)"
done
echo "DONE $(date -u +%FT%TZ)"
