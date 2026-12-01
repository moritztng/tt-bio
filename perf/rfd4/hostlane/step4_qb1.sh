#!/bin/bash
# rfn-bh-heads step 4: quiet-box G2 re-time of record on qb1 (p150a, 10-24 recipe, 5 warm batches each).
# Books all unblocked cards dynamically (CARDS=auto) and runs paired main vs branch legs on chip $CHIP (CHIP=auto picks first unblocked) under benchlock.sh.
#
#     step4_qb1.sh A_TREE B_TREE OUT    on qb1, detached; logs to OUT/step4.log, writes OUT/done
set -u
A=$(realpath "${1:?main tree}"); B=$(realpath "${2:?branch tree}"); OUT=$(realpath -m "${3:?out}")
CHIP=${CHIP:-auto}; CARDS=${CARDS:-auto}; WINDOW_S=${WINDOW_S:-2700}; WAIT_S=${WAIT_S:-50400}
CHIP_LOCKED=
[ "$CHIP" != auto ] && CHIP_LOCKED=$CHIP
ROOT=$HOME/rfd4-fair; IN=$ROOT/inputs; PY=$ROOT/env/bin/python; W=$ROOT/bundle
BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-bh-heads; BENCH=$HOME/.coworker/scripts/benchlock.sh
PCDST=moritz@pc:.coworker/state/rfn/bh-heads/step4/
mkdir -p "$OUT"; exec >>"$OUT/step4.log" 2>&1
now() { date -u +%FT%TZ; }
echo "start $(now) pid=$$ host=$(hostname) A=$(cat "$A/.sha") B=$(cat "$B/.sha") chip=$CHIP cards=$CARDS wait=${WAIT_S}s"
holders() { for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -q /dev/tenstorrent && echo "${p#/proc/}:$(cat "$p/comm" 2>/dev/null)"; done | tr "\n" " "; }
T0=$(date +%s)
window() {
    local n=0 se start h other c act cards_now tok chip_now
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
        if [ -n "$CHIP_LOCKED" ]; then
            chip_now="$CHIP_LOCKED"
        else
            chip_now="${cards_now%%,*}"
        fi
        case ",$cards_now," in
            *",$chip_now,"*) ;;
            *) [ $((n % 10)) = 0 ] && echo "wait $(now): chip $chip_now blocked (unblocked: [$cards_now])"; n=$((n + 1)); sleep 60; continue ;;
        esac
        se=$($BOOK add $OWNER "$cards_now" "$WINDOW_S" --note "rfn-bh-heads step 4 quiet-box 128 b32 / 256 b8 main vs exact+heads, 5 warm batches, chip $chip_now, whole box") || { echo "book refused: $se"; sleep 60; continue; }
        start=${se%% *}; h=$(holders); other=
        for c in 0 1 2 3; do
            for tok in $($BOOK active $c --except $OWNER 2>/dev/null || true); do
                case "$tok" in blocked:*) continue ;; esac
                other+="$tok "
            done
        done
        if [ "$(date +%s)" -ge "$start" ] && [ -z "$h" ] && [ -z "${other// /}" ]; then
            CHIP_LOCKED="$chip_now"
            echo "window open $(now) booking $se cards $cards_now chip $CHIP_LOCKED"
            return 0
        fi
        [ $((n % 10)) = 0 ] && echo "wait $(now): booking $se cards $cards_now chip $chip_now, holders [$h], booked [$other]"
        n=$((n + 1)); sleep 60
    done
}
run_leg() { # run_leg NAME TREE SIZE BATCH LANE [extra args]
    local name=$1 tree=$2 size=$3 b=$4 lane=$5 rc; shift 5
    [ -e "$OUT/$name.rc" ] && return 0
    window || return 1
    echo "leg $name start $(now) chip $CHIP_LOCKED load $(cut -d' ' -f1 /proc/loadavg) tree $(cat "$tree/.sha")"
    (
        export TT_VISIBLE_DEVICES=$CHIP_LOCKED TT_BIO_LEASE_CARDS=$CHIP_LOCKED TT_BIO_LEASE_HOLDER=worker:$OWNER
        export BENCHLOCK_MAXLOAD=4 BENCHLOCK_LOAD_WAIT_S=120 BENCHLOCK_WAIT_S=300
        cd "$tree" && PYTHONPATH=$tree "$BENCH" $OWNER -- timeout 900 "$PY" perf/rfd4/fair/run.py \
            --spec "$IN/pdl1-$size.yaml" --weights "$W" --out "$OUT/$name" --part p150a \
            --batch "$b" --lane-width "$lane" --batches 5 --max-attempts 6 --seed 2000 "$@" \
            > "$OUT/$name.log" 2>&1
    )
    rc=$?; echo "$rc" > "$OUT/$name.rc"
    echo "leg $name rc=$rc $(now) load $(cut -d' ' -f1 /proc/loadavg)"
    timeout 180 rsync -a --exclude="*.cif" "$OUT/" "$PCDST" || echo "rsync to pc failed"
}
window || exit 1
run_leg main-128-b32 "$A" 128 32 32
run_leg br-128-b32-ov "$B" 128 32 32 --overlap-writes
run_leg main-256-b8l8 "$A" 256 8 8
run_leg br-256-b8l8-ov "$B" 256 8 8 --overlap-writes
run_leg main-256-b8l4 "$A" 256 8 4
run_leg br-256-b8l4-ov "$B" 256 8 4 --overlap-writes
run_leg br-128-b32-ov-heads "$B" 128 32 32 --overlap-writes --heads-on-card
$BOOK rm $OWNER
echo "ALLDONE $(now)"; date -u +%s > "$OUT/done"
timeout 180 rsync -a --exclude="*.cif" "$OUT/" "$PCDST" || true
