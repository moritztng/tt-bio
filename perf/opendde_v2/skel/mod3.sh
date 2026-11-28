#!/bin/bash
# opendde-v2-wc-skel: module A/B of levers triatt_tail_pg (perf/opendde-v2/skel/tail_pg.py) and ws_hsplit_fgate
# (perf/opendde-v2/hsplit2/attr.py --fgate) on one qb2 chip behind book.py windows. Three waiters, one booking each:
#   smoke  owner opendde-v2-wc-skel       660 s   256 compile + numerics smoke of both levers
#   tail   owner opendde-v2-wc-skel-tail  1500 s  tail at 256/512/1024, base vs pg ABBA plus stage masks
#   hs     owner opendde-v2-wc-skel-hs    1500 s  transition at 256/512/1024, 7 reps interleaved
# A lever window whose smoke has not run yet runs it first, inside its own window; a failed smoke drops the window.
#   attr   owner opendde-v2-wc-skel-attr  600 s   tail at 512 and 1024, each DM stream off in turn (the block forms lose there)
# usage: mod3.sh TREE OUT smoke|tail|hs|attr
set -u
T=$1; OUT=$2; MODE=$3
BOOK="python3 $HOME/spd/feed/book.py"; PY=$HOME/tt-bio-dev/env/bin/python
case $MODE in smoke) OWNER=opendde-v2-wc-skel;; *) OWNER=opendde-v2-wc-skel-$MODE;; esac
umask 077; mkdir -p "$OUT"; say(){ echo "$(date -u +%FT%TZ) [$MODE] $*" >> "$OUT/run.log"; }
say "waiter pid $$ tree $T"
win(){   # win HOLD NOTE: book the card (0-2) whose window starts first, wait for it, hold its flock on fd 8; sets C
  # The card is picked once. `add` replaces the owner's booking, so probing the other cards again gives the slot up
  # for a moment and another row's re-add takes it (11-28: the 03:33Z smoke slot went to 05:22Z that way).
  local hold=$1 note=$2 best= bst c st
  while :; do
    if [ "$MODE" != smoke ] && [ -e "$OUT/smoke_$MODE.fail" ]; then
      $BOOK rm $OWNER >/dev/null 2>&1; say "smoke failed: window dropped"; exit 0
    fi
    if [ "$MODE" = smoke ] && [ -e "$OUT/smoke_tail.ok" ] && [ -e "$OUT/smoke_hs.ok" ]; then
      $BOOK rm $OWNER >/dev/null 2>&1; say "both smokes passed inside the lever windows: smoke window dropped"; exit 0
    fi
    if [ -z "$best" ]; then
      bst=
      for c in 0 1 2; do
        st=$($BOOK add $OWNER $c $hold --note "$note" 2>/dev/null | awk '{print $1}')
        [ -n "$st" ] && { [ -z "$bst" ] || [ "$st" -lt "$bst" ]; } && { best=$c; bst=$st; }
      done
      [ -z "$best" ] && { sleep 60; continue; }
      say "card $best picked, first start $(date -u -d @$bst +%H:%MZ)"
    fi
    st=$($BOOK add $OWNER $best $hold --note "$note" 2>/dev/null | awk '{print $1}')
    [ -z "$st" ] && { best=; sleep 60; continue; }   # the card took a block: pick again
    if [ -n "$st" ] && [ "$st" -le "$(date +%s)" ] && ! $BOOK active $best --except $OWNER >/dev/null \
       && ! fuser /dev/tenstorrent/$best >/dev/null 2>&1; then
      exec 8> "$HOME/spd_qb2_chip$best.lock"
      if flock -n 8; then C=$best; say "window card $C hold $hold load $(cut -d' ' -f1-3 /proc/loadavg)"; return 0; fi
    fi
    sleep 60
  done
}
done_win(){ flock -u 8; $BOOK rm $OWNER >/dev/null 2>&1; }
run(){   # run LOG TIMEOUT script args...
  local log=$1 to=$2; shift 2
  ( export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-skel
    export TT_METAL_CACHE=$OUT/cache-$MODE XDG_CACHE_HOME=$OUT/xdg-$MODE
    cd "$T" && PYTHONPATH=$T timeout -k 20 -s TERM "$to" "$PY" "$@" ) > "$log" 2>&1
}
smoke(){   # smoke tail|hs TAG: one 256 pass, writes smoke_<lever>.ok or .fail (first writer wins)
  local l=$1 tag=$2 rc
  if [ "$l" = tail ]; then
    run "$OUT/smoke_tail$tag.log" 270 "$T/perf/opendde-v2/skel/tail_pg.py" "$OUT/smoke_tail$tag" --n 256 \
        --arms start:b:0,start:p:0,end:b:0,end:p:0
    rc=$?; [ $rc -eq 0 ] && grep -q '"arm": "p".*"pg": true.*"finite": true' "$OUT/smoke_tail$tag/tail_pg.jsonl" || rc=9$rc
  else
    run "$OUT/smoke_hs$tag.log" 300 "$T/perf/opendde-v2/hsplit2/attr.py" --ns 256 --fgate --no-time --out "$OUT/smoke_hs$tag.jsonl"
    rc=$?; [ $rc -eq 0 ] && grep -q '"fgate": {"rel_rms"' "$OUT/smoke_hs$tag.jsonl" || rc=9$rc
  fi
  say "smoke $l$tag rc=$rc"
  [ -e "$OUT/smoke_$l.ok" ] || [ -e "$OUT/smoke_$l.fail" ] || { [ "$rc" = 0 ] && : > "$OUT/smoke_$l.ok" || : > "$OUT/smoke_$l.fail"; }
  [ "$rc" = 0 ]
}
case $MODE in
smoke)
  [ -e "$OUT/smoke_tail.ok" ] && [ -e "$OUT/smoke_hs.ok" ] && { say "both smokes already passed"; exit 0; }
  win 660 "wc-skel compile smoke 256: triatt_tail_pg + ws_hsplit_fgate ($(basename "$OUT")), one chip"
  [ -e "$OUT/smoke_tail.ok" ] || smoke tail ""
  [ -e "$OUT/smoke_hs.ok" ] || smoke hs ""
  done_win;;
tail)
  ARMS=start:b:0,start:p:0,start:p:0,start:b:0,start:b:44,start:p:44,start:b:1,start:p:1,start:b:2,start:p:2
  ARMS=$ARMS,startzt:b:0,startzt:p:0,startzt:p:0,startzt:b:0,end:b:0,end:p:0,end:p:0,end:b:0,end:b:108,end:p:108
  win 1500 "wc-skel tail module A/B triatt_tail_pg 256,512,1024 ($(basename "$OUT")), one chip"
  if [ -e "$OUT/smoke_tail.ok" ] || smoke tail _inwin; then
    run "$OUT/full_tail.log" 1080 "$T/perf/opendde-v2/skel/tail_pg.py" "$OUT/full_tail" --n 256,512,1024 --arms "$ARMS"
    say "full tail rc=$?"
  else
    say "tail smoke did not pass: no full tail run"
  fi
  done_win;;
hs)
  win 1500 "wc-skel transition module A/B ws_hsplit_fgate 256,512,1024 ($(basename "$OUT")), one chip"
  if [ -e "$OUT/smoke_hs.ok" ] || smoke hs _inwin; then
    run "$OUT/full_hs.log" 1080 "$T/perf/opendde-v2/hsplit2/attr.py" --ns 256,512,1024 --fgate --reps 7 --out "$OUT/full_hs.jsonl"
    say "full hsplit rc=$?"
  else
    say "hsplit smoke did not pass: no full hsplit run"
  fi
  done_win;;
attr)   # where the 1024 block forms lose under pg and the 512 ones do not: every DM stream off in turn, base and pg
  M="0 8 32 4 36 64 68 16 1"; ARMS=
  for s in startzt end; do for m in $M 108; do ARMS=$ARMS,$s:b:$m,$s:p:$m; done; done
  ARMS=${ARMS#,},end:b:128,end:p:128,end:b:236,end:p:236,start:b:0,start:p:0,start:b:8,start:p:8,start:b:32,start:p:32,start:b:4,start:p:4,start:b:44,start:p:44
  win 600 "wc-skel tail_pg DM attribution 512,1024 ($(basename "$OUT")), one chip, ~5 min"
  run "$OUT/attr_tail.log" 540 "$T/perf/opendde-v2/skel/tail_pg.py" "$OUT/attr_tail" --n 512,1024 --rounds 3 --arms "$ARMS"
  say "attr tail rc=$?"
  done_win;;
esac
say DONE
