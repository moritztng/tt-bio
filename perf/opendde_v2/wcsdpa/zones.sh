#!/bin/bash
# opendde-v2-wc-sdpa: Blackhole zone attribution of the trunk tri-att SDPA (zones.py). Attribution only, no timing claim.
# usage: zones.sh CARD TREE TIMEOUT [zones.py args], the tree at ~/conf/opendde-v2/wc-sdpa/tree-TREE (a sha, or a sha with a
# suffix when zonehash.py refuses the plain name). book.py add, never take: grade lanes and the s13g re-time outrank us.
set -u
C=$1; SHA=$2; TO=$3; shift 3; OWNER=opendde-v2-wc-sdpa-c$C; BOOK="python3 $HOME/spd/feed/book.py"
D=$HOME/conf/opendde-v2/wc-sdpa; T=$D/tree-$SHA; OUT=$D/zones-$SHA-c$C
PY=$HOME/tt-bio-dev/env/bin/python; METAL=$HOME/tt-metal-b2z
umask 077; mkdir -p "$OUT"; say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
say "waiter pid $$ card $C sha $SHA"
python3 "$T/perf/opendde_v2/wcsdpa/zonehash.py" "$T" >> "$OUT/run.log" 2>&1 || { say "zone hash collision under $T, nothing booked"; exit 65; }
# a release leg holds the chip lock across its whole leg and may overrun its booking: wait it out, never give up
exec 8> "$HOME/spd_qb2_chip$C.lock"
while :; do
  st=$($BOOK add $OWNER $C $((TO+300)) --note "wc-sdpa tri-att SDPA zone attribution $SHA, one chip, attribution only" | awk '{print $1}')
  [ -n "$st" ] && [ "$st" -le "$(date +%s)" ] && ! $BOOK active $C --except $OWNER >/dev/null \
    && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1 && flock -n 8 && break
  sleep 20
done
export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-sdpa
say "start load $(cut -d' ' -f1-3 /proc/loadavg) aiclk $(cat /sys/class/tenstorrent/tenstorrent!$C/tt_aiclk 2>/dev/null)"
( export TT_METAL_HOME=$METAL PYTHONPATH=$T:$METAL/ttnn:$METAL/tools:$METAL
  export LD_LIBRARY_PATH=$METAL/build_Release/lib:$HOME/spd/spd-census/syslib TT_METAL_LOGS_PATH=$OUT/tt-logs
  export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 TT_BIO_TRIATT_ZONES=1
  export TT_METAL_PROFILER_DIR=$OUT/profiler TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
  cd "$OUT" && timeout -s TERM $TO timeout -s INT $((TO-60)) $PY $T/perf/opendde_v2/wcsdpa/zones.py "$OUT" "$@" ) > "$OUT/zones.log" 2>&1
say "zones rc=$? arms failed: $(grep -c '"error"' "$OUT/zones.jsonl" 2>/dev/null)"
# this profiler build writes ONE device log at close: split it per arm and thread, then drop the 460 MB CSV
CSV=$(find "$OUT/profiler" -name profile_log_device.csv | head -1)
[ -n "$CSV" ] && nice python3 "$T/perf/opendde_v2/wcsdpa/reparse.py" "$OUT/zones.jsonl" "$CSV" > "$OUT/zones.parsed.jsonl" 2> "$OUT/reparse.err" \
  && say "reparse ok $(wc -l < "$OUT/zones.parsed.jsonl") arms" && rm -f "$CSV"
$BOOK rm $OWNER >/dev/null 2>&1; say DONE
