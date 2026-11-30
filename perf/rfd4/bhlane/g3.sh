#!/bin/bash
# qb1 (p150a): the board leg, then the RFD4 gate cells on the 10-24 recipe (perf/rfd4/fair/run.py --part p150a, five
# warm batches an arm), one arm at a time on chip $CHIP. The arms are read from $ARMS_FILE when the window opens, so a
# later pass can change them: "board" = lanes.py at 256 tokens, 8 designs in lanes of 4, 2 reps, every digest written
# (the same leg runs on a qb2 p300c from the same tree); "S:B[:L]" = run.py at S tokens, batch B, lanes of L.
#
#     CHIP=3 CARDS=1,2,3 g3.sh OUT ARMS_FILE     on qb1, detached; log OUT/g3.log, OUT/done when every arm has ended
#
# run.py refuses a p150a line while another pid holds a TT device, so the window is the whole box (all four chips
# booked). Nothing here resets a chip, reloads the driver or touches the BMC. A wedged arm ends on its timeout.
set -u
OUT=$1; ARMS_FILE=$2; CHIP=${CHIP:-3}; CARDS=${CARDS:-0,1,2,3}  # leave a cardblocked chip out: it has no holder
TREE=$(cd "$(dirname "$0")/../../.." && pwd); ROOT=~/rfd4-fair; IN=$ROOT/inputs; PY=$ROOT/env/bin/python
BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-bh-lane; WINDOW_S=${WINDOW_S:-6000}; WAIT_S=${WAIT_S:-43200}
PCDST=moritz@pc:.coworker/state/rfn/bh-lane/g3/
mkdir -p "$OUT"; exec >>"$OUT/g3.log" 2>&1
now() { date -u +%FT%TZ; }
echo "start $(now) pid=$$ host=$(hostname) tree $(cat "$TREE/.sha") chip $CHIP"
holders() { for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -q /dev/tenstorrent && echo "${p#/proc/}:$(cat "$p/comm" 2>/dev/null)"; done | tr "\n" " "; }
T0=$(date +%s)
window() {  # hold until our booking has started, nobody else is booked on a chip and no pid holds a device
    local n=0 se start h other c
    while :; do
        [ $(($(date +%s) - T0)) -lt "$WAIT_S" ] || { echo "GIVEUP: no window in ${WAIT_S}s $(now)"; return 1; }
        se=$($BOOK add $OWNER $CARDS "$WINDOW_S" --note "rfn-bh-lane RFD4 gate cells 256 b8 lane 8 / 4, 128 b32, 512 b16, board leg, timing, chip $CHIP, whole box") || { echo "book refused: $se"; sleep 60; continue; }
        start=${se%% *}; h=$(holders); other=
        for c in 0 1 2 3; do other+=$($BOOK active $c --except $OWNER 2>/dev/null | tr "\n" " "); done
        [ "$(date +%s)" -ge "$start" ] && [ -z "$h" ] && [ -z "${other// /}" ] && { echo "window open $(now) booking $se"; return 0; }
        [ $((n % 10)) = 0 ] && echo "wait $(now): booking $se, holders [$h], booked [$other]"
        n=$((n + 1)); sleep 60
    done
}
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:$OWNER PYTHONPATH=$TREE:$TREE/perf
window || exit 1
ARMS=$(cat "$ARMS_FILE"); echo "arms: $ARMS"
for a in $ARMS; do
    [ -e "$OUT/$a.rc" ] && continue
    window || break
    echo "arm $a start $(now) load $(cut -d' ' -f1 /proc/loadavg)"
    if [ "$a" = board ]; then
        timeout 900 "$PY" "$TREE/perf/rfd4/bhlane/lanes.py" --spec "$IN/pdl1-256.yaml" --weights "$ROOT/bundle" \
            --out "$OUT/board.json" --designs 8 --widths 4 --reps 2 > "$OUT/board.log" 2>&1
    else
        IFS=: read -r s b lw <<< "$a"
        timeout "$([ "$s" = 512 ] && echo 4200 || echo 1500)" "$PY" "$TREE/perf/rfd4/fair/run.py" \
            --spec "$IN/pdl1-$s.yaml" --weights "$ROOT/bundle" --out "$OUT/main-$s-b$b${lw:+l$lw}" --part p150a \
            --batch "$b" ${lw:+--lane-width "$lw"} | grep -E '"kind": "(cold|summary|error|abort)"|Error'
    fi
    rc=${PIPESTATUS[0]}; echo "$rc" > "$OUT/$a.rc"; echo "arm $a rc=$rc $(now) load $(cut -d' ' -f1 /proc/loadavg)"
    timeout 300 rsync -a --exclude="*.cif" "$OUT/" "$PCDST" || echo "rsync to pc failed"
done
$BOOK rm $OWNER
echo "ALLDONE $(now)"; date -u +%s > "$OUT/done"
timeout 300 rsync -a --exclude="*.cif" "$OUT/" "$PCDST"
