#!/bin/bash
# rfn-wh-rest on one booked Blackhole chip: whole RFD4 designs at 512 b1 with and without `pair_recycle`.
# The trunk is traced on Blackhole and a trace holds the arm it was captured with, so each arm is its own
# process, ordered off, on, on, off, ROUNDS times with DESIGNS designs a leg (the first compiles); the first
# leg runs main's tt_bio, whose digest must equal the off arm's (`rne_add`'s rounding moved into a shared
# header). Every row carries AICLK and the host load.
#   rest_bh_design.sh TREE CHIP OUT [SECONDS] [MAIN_TREE]     detach it; it books the chip and logs to OUT/chain.log
set -u
TREE=$(realpath "${1:?tree}"); N=${2:?chip}; OUT=$(realpath -m "${3:?out}"); SECS=${4:-1500}; MAIN=${5:+$(realpath "$5")}
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; SPEC=${SPEC:-$HOME/rfn-census/inputs/pdl1-512.yaml}
BOOK="python3 $HOME/spd/feed/book.py"; OWN=rfn-wh-rest
NOTE="rfn-wh-rest RFD4 512 b1 designs, pair_recycle off/on/on/off + main digest, timing, one chip"
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/.sha") chip $N"
DEADLINE=$(( $(date +%s) + ${WAIT_S:-43200} ))
while :; do   # re-adding pulls the window earlier when the work ahead ends early
  read -r S E < <($BOOK add $OWN "$N" "$SECS" --note "$NOTE")
  now=$(date +%s); [ "$S" -le "$now" ] && break
  [ "$now" -gt "$DEADLINE" ] && { stamp "no window by the deadline"; $BOOK rm $OWN; exit 4; }
  sleep $(( S - now < 60 ? S - now : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 600 9 || { stamp "lock timeout"; $BOOK rm $OWN; exit 3; }
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:$OWN
cd "$TREE"
run() {  # run NAME LEVERS [TREE_OF_TT_BIO]
  local name=$1 pp=${3:-$TREE}
  [ -s "$OUT/$name/idle.jsonl" ] && return
  [ $(( E - $(date +%s) )) -lt 240 ] && { stamp "window short, skip $name"; return; }
  TT_BIO_LEVERS=$2 PYTHONPATH=$pp:$TREE/perf timeout 420 "$PY" perf/rfd4/e2e/host_idle.py --spec "$SPEC" --weights "$W" \
    --out "$OUT/$name" --tag "$name" --designs "${DESIGNS:-4}" > "$OUT/$name.log" 2>&1
  stamp "$name rc=$? (tt_bio from $(cat "$pp/.sha"))"
}
[ -n "$MAIN" ] && run main "" "$MAIN"   # first: the digest holds the code's landing, the timing does not
for r in $(seq 1 "${ROUNDS:-1}"); do   # off on on off a round cancels a host load that drifts
  run off${r}a ""; run on${r}a +pair_recycle; run on${r}b +pair_recycle; run off${r}b ""
done
$BOOK rm $OWN
stamp ALLDONE
