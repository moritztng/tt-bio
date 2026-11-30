#!/bin/bash
# Re-time the three RFD4 gate cells of state/rfd4/VERDICT.json on a p150a with today's main: 128 b32, 256 b8 in
# lanes of 4, 512 b16 in lanes of 1, the 10-24 recipe (perf/rfd4/fair/run.py --part p150a, card 0, five clean batches).
#
#     g2.sh OUT [ARMS]        on qb1, detached; log OUT/g2.log, OUT/done when every arm has ended
#
# run.py refuses a p150a line while another pid holds a TT device, so the window is the whole box: all four chips
# are booked under OWNER (the only owner cardblock-qb1-* lets through) and the book is read again before every arm.
# Nothing here resets a chip, reloads the driver or touches the BMC. A wedged arm ends on its timeout and is reported.
set -u
OUT=$1; ARMS=${2:-128:32 256:8:4 512:16:1}
ROOT=~/rfd4-fair; TREE=$ROOT/g2main; IN=$ROOT/inputs; PY=$ROOT/env/bin/python; BOOK="python3 $HOME/spd/feed/book.py"
OWNER=fleet-rfn-bh-batch-g2; CARDS=0,1,2,3; WINDOW_S=${WINDOW_S:-4800}; WAIT_S=${WAIT_S:-36000}
PCDST=moritz@pc:.coworker/state/rfn/bh-batch/g2/
mkdir -p "$OUT"; exec >>"$OUT/g2.log" 2>&1
now() { date -u +%FT%TZ; }
echo "start $(now) pid=$$ host=$(hostname) tree $(git -C "$TREE" rev-parse HEAD) arms: $ARMS"
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no)" ] || { echo "REFUSE: $TREE dirty"; exit 3; }
for a in $ARMS; do
    s=${a%%:*}
    want=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"][sys.argv[2]]["sha256"])' "$IN/INDEX.json" "pdl1-$s.yaml") || exit 3
    [ "$(sha256sum < "$IN/pdl1-$s.yaml" | cut -d" " -f1)" = "$want" ] || { echo "REFUSE: pdl1-$s.yaml not frozen"; exit 3; }
done
holders() { for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -q /dev/tenstorrent && echo "${p#/proc/}:$(cat "$p/comm" 2>/dev/null)"; done | tr "\n" " "; }
T0=$(date +%s)
window() {  # hold until our booking has started, nobody else is booked on a chip and no pid holds a device
    local n=0 se start h other c
    while :; do
        [ $(($(date +%s) - T0)) -lt "$WAIT_S" ] || { echo "GIVEUP: no window in ${WAIT_S}s $(now)"; return 1; }
        se=$($BOOK add $OWNER $CARDS "$WINDOW_S" --note "rfn-bh-batch G2 gate cells on main, D-chs-qb1-rfn-g2") || { echo "book refused: $se"; sleep 60; continue; }
        start=${se%% *}; h=$(holders); other=
        for c in 0 1 2 3; do other+=$($BOOK active $c --except $OWNER 2>/dev/null | tr "\n" " "); done
        [ "$(date +%s)" -ge "$start" ] && [ -z "$h" ] && [ -z "${other// /}" ] && { echo "window open $(now) booking $se"; return 0; }
        [ $((n % 10)) = 0 ] && echo "wait $(now): booking $se, holders [$h], booked [$other]"
        n=$((n + 1)); sleep 60
    done
}
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:rfn-bh-batch
for a in $ARMS; do
    IFS=: read -r s b lw <<< "$a"; d="$OUT/main-$s-b$b${lw:+l$lw}"
    window || break
    uptime
    echo "arm $s b$b${lw:+ lanes of $lw} start $(now)"
    PYTHONPATH=$TREE timeout "$([ "$s" = 512 ] && echo 4200 || echo 1500)" "$PY" "$TREE/perf/rfd4/fair/run.py" \
        --spec "$IN/pdl1-$s.yaml" --weights "$ROOT/bundle" --out "$d" --part p150a --batch "$b" ${lw:+--lane-width "$lw"} \
        | grep -E '"kind": "(cold|summary|error|abort)"|Error'
    echo "arm $s b$b rc=${PIPESTATUS[0]} $(now)"
    timeout 300 rsync -a --exclude="*.cif" "$OUT/" "$PCDST" || echo "rsync to pc failed"
done
$BOOK rm $OWNER
echo "ALLDONE $(now)"; date -u +%s > "$OUT/done"
timeout 300 rsync -a --exclude="*.cif" "$OUT/" "$PCDST"
