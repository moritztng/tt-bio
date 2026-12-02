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
OUT=$1; ARMS_FILE=$2; CHIP=${CHIP:-auto}; CARDS=${CARDS:-auto}  # auto skips cardblocked chips dynamically
TREE=$(cd "$(dirname "$0")/../../.." && pwd); ROOT=~/rfd4-fair; IN=$ROOT/inputs; PY=$ROOT/env/bin/python
BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-bh-lane; WINDOW_S=${WINDOW_S:-6000}; WAIT_S=${WAIT_S:-43200}
PCDST=moritz@pc:.coworker/state/rfn/bh-lane/g3/
mkdir -p "$OUT"; exec >>"$OUT/g3.log" 2>&1
now() { date -u +%FT%TZ; }
echo "start $(now) pid=$$ host=$(hostname) tree $(cat "$TREE/.sha") chip $CHIP cards $CARDS wait ${WAIT_S}s"
holders() { for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -q /dev/tenstorrent && echo "${p#/proc/}:$(cat "$p/comm" 2>/dev/null)"; done | tr "\n" " "; }
T0=$(date +%s)
window() {  # hold until our booking has started, nobody else is booked on a chip and no pid holds a device
    local n=0 se start h other c act cards_now tok chip
    while :; do
        [ $(($(date +%s) - T0)) -lt "$WAIT_S" ] || { echo "GIVEUP: no window in ${WAIT_S}s $(now)"; return 1; }
        if [ "$CARDS" = auto ]; then
            cards_now=
            for c in 0 1 2 3; do
                act=$($BOOK active $c --except $OWNER 2>/dev/null || true)
                case " $act " in *" blocked:"*) continue ;; esac
                cards_now="${cards_now:+$cards_now,}$c"
            done
        else
            cards_now="$CARDS"
        fi
        if [ -z "$cards_now" ]; then
            [ $((n % 10)) = 0 ] && echo "wait $(now): all cards blocked"
            n=$((n + 1)); sleep 60; continue
        fi
        if [ "$CHIP" = auto ]; then
            chip=${cards_now%%,*}
        else
            chip=$CHIP
            case ",$cards_now," in
                *",$chip,"*) ;;
                *) [ $((n % 10)) = 0 ] && echo "wait $(now): chip $chip blocked (unblocked: [$cards_now])"; n=$((n + 1)); sleep 60; continue ;;
            esac
        fi
        se=$($BOOK add $OWNER "$cards_now" "$WINDOW_S" --note "rfn-bh-lane RFD4 gate cells 256 b8 lane 8 / 4, 128 b32, 512 b16, board leg, timing, chip $chip, whole box") || { echo "book refused: $se"; sleep 60; continue; }
        start=${se%% *}; h=$(holders); other=
        for c in 0 1 2 3; do
            for tok in $($BOOK active $c --except $OWNER 2>/dev/null || true); do
                case "$tok" in blocked:*) continue ;; esac
                other+="$tok "
            done
        done
        if [ "$(date +%s)" -ge "$start" ] && [ -z "$h" ] && [ -z "${other// /}" ]; then
            export TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip
            echo "window open $(now) booking $se cards $cards_now chip $chip"
            return 0
        fi
        [ $((n % 10)) = 0 ] && echo "wait $(now): booking $se cards $cards_now chip $chip, holders [$h], booked [$other]"
        n=$((n + 1)); sleep 60
    done
}
export TT_BIO_LEASE_HOLDER=worker:$OWNER PYTHONPATH=$TREE:$TREE/perf
window || exit 1
ARMS=$(cat "$ARMS_FILE"); echo "arms: $ARMS"
for a in $ARMS; do
    [ -e "$OUT/$a.rc" ] && continue
    window || break
    echo "arm $a start $(now) load $(cut -d' ' -f1 /proc/loadavg)"
    if [ "$a" = board ]; then
        timeout 900 "$PY" "$TREE/perf/rfd4/bhlane/lanes.py" --spec "$IN/pdl1-256.yaml" --weights "$ROOT/bundle" \
            --out "$OUT/board.json" --designs 8 --widths 4 --reps 2 > "$OUT/board.log" 2>&1
        rc=$?
    else
        IFS=: read -r s b lw <<< "$a"
        timeout "$([ "$s" = 512 ] && echo 4200 || echo 1500)" "$PY" "$TREE/perf/rfd4/fair/run.py" \
            --spec "$IN/pdl1-$s.yaml" --weights "$ROOT/bundle" --out "$OUT/main-$s-b$b${lw:+l$lw}" --part p150a \
            --batch "$b" ${lw:+--lane-width "$lw"} > "$OUT/arm-$a.log" 2>&1
        rc=$?
        grep -E '"kind": "(cold|summary|error|abort)"|Error' "$OUT/arm-$a.log" || true
    fi
    echo "$rc" > "$OUT/$a.rc"; echo "arm $a rc=$rc $(now) load $(cut -d' ' -f1 /proc/loadavg)"
    timeout 300 rsync -a --exclude="*.cif" "$OUT/" "$PCDST" || echo "rsync to pc failed"
done
$BOOK rm $OWNER
echo "ALLDONE $(now)"; date -u +%s > "$OUT/done"
timeout 300 rsync -a --exclude="*.cif" "$OUT/" "$PCDST"
