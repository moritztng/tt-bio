#!/bin/bash
# GATE for fold_ab.sh: run the apb_qkvg module check (qkvg_check.py at N 512 and 2048) on CHIP inside the fold's own
# booked window, then qkvg_gate.py on its result. rc 0 only on a paying, equal-columns, in-clock check.
# usage: qkvg_inwin.sh CHIP OUT   (TREE = this script's tree; OUT gets check.jsonl + probe.log)
set -u
C=$1; OUT=$2; T=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; METAL=$HOME/tt-metal-b2z
mkdir -p "$OUT"
( export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-apb
  export TT_METAL_HOME=$METAL PYTHONPATH=$T:$METAL/ttnn:$METAL/tools:$METAL
  export LD_LIBRARY_PATH=$METAL/build_Release/lib TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
  cd "$OUT" && timeout -s INT 840 $PY "$T/perf/opendde-v2/wcapb/qkvg_check.py" "$OUT/check.jsonl" 512 2048 ) > "$OUT/probe.log" 2>&1
echo "check rc=$?"
python3 "$T/perf/opendde-v2/wcapb/qkvg_gate.py" "$OUT/check.jsonl" 512 2048
