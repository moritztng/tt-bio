#!/bin/bash
# opendde-v2-wc-skel: module A/B of lever triatt_tail_pg (perf/opendde_v2/skel/tail_pg.py) on one qb2 chip behind book.py
# windows, one waiter and one booking a mode:
#   tail   owner opendde-v2-wc-skel-tail  1500 s  tail at 256/512/1024, base vs pg ABBA plus stage masks
#   attr   owner opendde-v2-wc-skel-attr  600 s   tail at 512 and 1024, each DM stream off in turn (the block forms lose
#                                              there), plus pg with the gate in its own row (arm s)
# The tail window runs a 256 smoke first if none has passed in OUT.
# usage: mod3.sh TREE OUT tail|attr
set -u
T=$1; OUT=$2; MODE=$3
BOOK="python3 $HOME/spd/feed/book.py"; PY=$HOME/tt-bio-dev/env/bin/python
OWNER=opendde-v2-wc-skel-$MODE
umask 077; mkdir -p "$OUT"; say(){ echo "$(date -u +%FT%TZ) [$MODE] $*" >> "$OUT/run.log"; }
say "waiter pid $$ tree $T"
book_span(){   # prints "start end" if OWNER already holds a live booking on card $1
  python3 -c 'import sys, time; sys.path.insert(0, "/home/ttuser/spd/feed"); import book
now = int(time.time())
for s, e, o, cs, _ in book.read(now):
    if o == sys.argv[1] and int(sys.argv[2]) in cs and e > now:
        print(s, e); break' "$OWNER" "$1" 2>/dev/null
}
win(){   # win HOLD NOTE: book the card whose window starts first, hold that queue spot, wait for it, hold flock on fd 8; sets C
  local hold=$1 note=$2 best= bst c st en nxt now
  while :; do
    if [ -z "$best" ]; then
      bst=
      for c in ${CARDS:-0 1 2 3}; do
        st=$($BOOK add $OWNER $c $hold --note "$note" 2>/dev/null | awk '{print $1}')
        [ -n "$st" ] && { [ -z "$bst" ] || [ "$st" -lt "$bst" ]; } && { best=$c; bst=$st; }
      done
      [ -z "$best" ] && { sleep 30; continue; }
      st=$($BOOK add $OWNER $best $hold --note "$note" 2>/dev/null | awk '{print $1}')
      say "card $best picked, booked $(date -u -d @${st:-$bst} +%H:%MZ)"
    fi
    read -r st en <<< "$(book_span "$best")"
    if [ -z "$st" ]; then
      st=$($BOOK add $OWNER $best $hold --note "$note" 2>/dev/null | awk '{print $1}')
      [ -z "$st" ] && { best=; sleep 30; continue; }   # the card took a block: pick again
      say "card $best re-booked $(date -u -d @$st +%H:%MZ)"
    fi
    now=$(date +%s)
    if [ "$st" -gt "$now" ] && ! $BOOK active $best --except $OWNER >/dev/null \
       && ! fuser /dev/tenstorrent/$best >/dev/null 2>&1; then
      nxt=$($BOOK next $best --except $OWNER 2>/dev/null || echo 0)
      if [ -n "$nxt" ] && [ "$nxt" -ge "$((now + hold))" ]; then
        st=$($BOOK add $OWNER $best $hold --note "$note" 2>/dev/null | awk '{print $1}')
        say "card $best pulled to $(date -u -d @$st +%H:%MZ)"
      fi
    fi
    if [ -n "$st" ] && [ "$st" -le "$(date +%s)" ] && ! $BOOK active $best --except $OWNER >/dev/null \
       && ! fuser /dev/tenstorrent/$best >/dev/null 2>&1; then
      exec 8> "$HOME/spd_qb2_chip$best.lock"
      if flock -n 8; then C=$best; say "window card $C hold $hold load $(cut -d' ' -f1-3 /proc/loadavg)"; return 0; fi
    fi
    sleep 15
  done
}
done_win(){ flock -u 8; $BOOK rm $OWNER >/dev/null 2>&1; }
run(){   # run LOG TIMEOUT script args...
  local log=$1 to=$2; shift 2
  ( export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-skel
    export TT_METAL_CACHE=$OUT/cache-$MODE XDG_CACHE_HOME=$OUT/xdg-$MODE
    cd "$T" && PYTHONPATH=$T timeout -k 20 -s TERM "$to" "$PY" "$@" ) > "$log" 2>&1
}
smoke(){   # one 256 pass of the lever, writes smoke_tail.ok or .fail
  local rc
  run "$OUT/smoke_tail.log" 270 "$T/perf/opendde_v2/skel/tail_pg.py" "$OUT/smoke_tail" --n 256 \
      --arms start:b:0,start:p:0,end:b:0,end:p:0
  rc=$?; [ $rc -eq 0 ] && grep -q '"arm": "p".*"pg": true.*"finite": true' "$OUT/smoke_tail/tail_pg.jsonl" || rc=9$rc
  say "smoke rc=$rc"
  [ "$rc" = 0 ] && : > "$OUT/smoke_tail.ok" || : > "$OUT/smoke_tail.fail"
  [ "$rc" = 0 ]
}
case $MODE in
tail)
  ARMS=start:b:0,start:p:0,start:p:0,start:b:0,start:b:44,start:p:44,start:b:1,start:p:1,start:b:2,start:p:2
  ARMS=$ARMS,startzt:b:0,startzt:p:0,startzt:p:0,startzt:b:0,end:b:0,end:p:0,end:p:0,end:b:0,end:b:108,end:p:108
  win 1500 "wc-skel tail module A/B triatt_tail_pg 256,512,1024 ($(basename "$OUT")), one chip"
  if [ -e "$OUT/smoke_tail.ok" ] || smoke; then
    run "$OUT/full_tail.log" 1080 "$T/perf/opendde_v2/skel/tail_pg.py" "$OUT/full_tail" --n 256,512,1024 --arms "$ARMS"
    say "full tail rc=$?"
  else
    say "tail smoke did not pass: no full tail run"
  fi
  done_win;;
attr)   # where the 1024 block forms lose under pg and the 512 ones do not: every DM stream off in turn, base and pg
  M="0 8 32 4 36 64 68 16 1"; ARMS=
  for s in startzt end; do for m in $M 108; do ARMS=$ARMS,$s:b:$m,$s:p:$m; done; done
  ARMS=${ARMS#,},startzt:s:0,end:s:0,start:s:0,startzt:s:108,end:s:108,start:s:44,end:b:128,end:p:128,end:b:236,end:p:236,start:b:0,start:p:0,start:b:8,start:p:8,start:b:32,start:p:32,start:b:4,start:p:4,start:b:44,start:p:44
  win 600 "wc-skel tail_pg DM attribution 512,1024 ($(basename "$OUT")), one chip, ~5 min"
  run "$OUT/attr_tail.log" 540 "$T/perf/opendde_v2/skel/tail_pg.py" "$OUT/attr_tail" --n 512,1024 --rounds 3 --arms "$ARMS"
  say "attr tail rc=$?"
  done_win;;
pipe)   # bank stagger (nb), startzt pipeline (zp), end half-tile z_cb + 2-deep s_cb/t_cb (th), base and pg at 512,1024
  ARMS=startzt:b:0,startzt:b+nb:0,startzt:b+zp:0,startzt:b+nb+zp:0,startzt:p:0,startzt:p+nb:0,startzt:p+zp:0,startzt:p+nb+zp:0,startzt:b+nb+zp:0,startzt:b:0
  ARMS=$ARMS,end:b:0,end:b+nb:0,end:b+th:0,end:b+nb+th:0,end:p:0,end:p+nb:0,end:p+th:0,end:p+nb+th:0,end:b+nb+th:0,end:b:0
  ARMS=$ARMS,start:b:0,start:p:0
  win 420 "wc-skel tail nbank+ztpipe+tpipeh A/B 512,1024 ($(basename "$OUT")), one chip, ~4 min"
  run "$OUT/pipe_tail.log" 380 "$T/perf/opendde_v2/skel/tail_pg.py" "$OUT/pipe_tail" --n 512,1024 --rounds 3 --arms "$ARMS"
  say "pipe tail rc=$?"
  done_win;;
esac
say DONE
