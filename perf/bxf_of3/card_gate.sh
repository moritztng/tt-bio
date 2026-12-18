# bxf-of3: may this lane touch qb2 chip 0 right now?  Source it; call `of3_gate <chip> <log>`.
#
# Written after 2026-12-18T18:59Z, when of3_ratecell.sh ran rate.py on qb2 chip 0 inside
# flx4-referee's cardblock and booking window and the referee had to stop it. Two authorities
# say no, and a lane has to read BOTH before every launch, not once at the top:
#
#   * the qb2 card arbiter (~/spd/feed/book.py): the chip is ours only while `active` names us;
#   * the cardblock, which lives on PC and is invisible from qb2 -- so read it over ssh rather
#     than assume a file that cannot be seen is not there.
of3_gate() {                                  # chip, logfile -> rc 0 = go
  local chip=$1 log=$2 who
  who=$(cd /home/ttuser/spd/feed && python3 book.py active "$chip" 2>/dev/null)
  if [ "$who" != "fleet-bxf-of3" ]; then
    echo "$(date -u +%FT%TZ) GATE chip $chip: booking held by '${who:-nobody}', not us" >> "$log"
    return 1
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 moritz@pc \
       "test -e ~/.coworker/state/cardblock-qb2-$chip" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) GATE chip $chip: cardblock-qb2-$chip stands" >> "$log"
    return 1
  fi
  return 0
}

of3_gate_wait() {                             # chip, logfile, max minutes -> rc 0 = go
  local chip=$1 log=$2 mins=${3:-480} i
  for i in $(seq 1 "$mins"); do
    of3_gate "$chip" "$log" && return 0
    sleep 60
  done
  echo "$(date -u +%FT%TZ) GATE chip $chip: gave up after $mins min" >> "$log"
  return 1
}
