#!/bin/bash
# opendde-v2-wc-trunk: triatt_ln LN_SHARE_WIDE (lns_ab.py), tri-att blocks S 256/512/1024 c 512 H 16, on one qb2 chip in its own
# arbiter window. Usage: ctr_ab.sh CARD TREE
set -u
C=$1; T=$2; OUT=$HOME/conf/opendde-v2/wc-trunk/lns-$(date -u +%m%dT%H%M)
OWNER=fleet-opendde-v2-wc-trunk-lns; BOOK="python3 $HOME/spd/feed/book.py"
[ "$C" = 3 ] && { echo "c3 is node 3, flat 800 MHz: refused"; exit 2; }
umask 077; mkdir -p "$OUT"; echo "$OUT" > $HOME/conf/opendde-v2/wc-trunk/LATEST_LNS
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
while :; do
  st=$($BOOK add $OWNER $C 1500 --note "wc-trunk triatt_ln LN_SHARE_WIDE kernel A/B (card-only, no fold)" | awk '{print $1}')
  if [ -n "$st" ] && [ "$st" -le "$(date +%s)" ] && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1; then break; fi
  sleep 60
done
exec 8> "$HOME/spd_qb2_chip$C.lock"; flock 8
PY=$HOME/tt-bio-dev/env/bin/python; METAL=$HOME/tt-metal-b2z
export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-trunk
export TT_METAL_HOME=$METAL PYTHONPATH=$T:$METAL/ttnn:$METAL/tools:$METAL
export LD_LIBRARY_PATH=$METAL/build_Release/lib:$HOME/spd/spd-census/syslib TT_METAL_LOGS_PATH=$OUT/tt-logs
export TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
say "start card $C tree $T load $(cut -d' ' -f1-3 /proc/loadavg)"
cd "$OUT"
timeout -s INT 1380 $PY -c "
import sys, runpy
from tt_bio.main import ensure_p300_mesh_descriptor; ensure_p300_mesh_descriptor()
sys.argv = ['lns_ab.py', '$OUT/ab.jsonl', '256:512:16:0', '512:512:16:0', '512:512:16:1', '1024:512:16:0']
runpy.run_path('$T/perf/opendde_v2/wctrunk/lns_ab.py', run_name='__main__')
" > "$OUT/bench.log" 2>&1
say "rc=$?"
$BOOK rm $OWNER >/dev/null 2>&1
say done
