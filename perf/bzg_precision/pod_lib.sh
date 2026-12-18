# Shared .33 pod watch (charter state/bzg/CHARTER.md). A BZG row is not foreign to another BZG row: every row
# runs under /home/ttuser/bzg, and a sibling's chip reset is `tt-smi -r <chips>` with cwd /home/ttuser/bzg/<row>
# (bzg-orchestrator 2026-12-16T12:25Z), whose cmdline is the tt-smi venv path. Match on cwd as well as cmdline,
# or a sibling's reset reads as an intruder and kills our arms (it did at 12:19:56Z).
CLAIM=${CLAIM:-/mnt/tt-data/pod_lock/claim}
# Lines already in the claim file when the library loads are history, not new arrivals.
CLAIM_N0=${CLAIM_N0:-$(wc -l < "$CLAIM" 2>/dev/null || echo 0)}

# A pid from `fuser` is a SNAPSHOT: by the time we classify it the process may be gone, and every read below
# then comes back empty. Empty must read as "gone", never as "not ours" - `bzg-powercap-160w`'s keeper (live
# since 2026-12-17T22:44:53Z) runs a ~30 ms `tdp <node> telem` on 26 nodes a round, so `fuser` catches one
# mid-exit regularly. At 22:56:12Z that killed this row's 60-job grade sweep with the reason
# `foreign chip holder pid 216486:` - an empty cmdline, which is the signature of the race, not of an intruder.
# Nothing is given up by failing closed: a REAL intruder's job lasts minutes and every guard re-polls within
# 60 s, so it is caught on the next round with a cmdline that reads.
bzg_proc() {   # 0 if pid $1 belongs to the BZG campaign (any row), or is already gone
  local p=$1 cmd owner
  owner=$(stat -c %U /proc/$p 2>/dev/null)
  [ -n "$owner" ] || return 0                     # exited between fuser and here, not an intruder
  [ "$owner" = ttuser ] || return 1               # a live process owned by someone else IS an intruder
  cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  echo "$cmd" | grep -q /home/ttuser/bzg && return 0
  case "$(readlink /proc/$p/cwd 2>/dev/null)" in /home/ttuser/bzg*) return 0 ;; esac
  # A sibling row's reset over ssh has cwd=/home/ttuser, so cwd misses it (it did at 23:58:44Z). The shared
  # tt-smi venv run by ttuser on .33 is campaign tooling by construction: nobody outside the campaign has a
  # ttuser shell here (the other pod tenant works in containers on other hosts and shows up as a CLAIM line).
  echo "$cmd" | grep -q '/opt/tenstorrent/tt-tools/tt-smi/' && return 0
  [ -d /proc/$p ] && [ -n "$cmd" ] || return 0    # vanished, or unreadable, while we classified it
  return 1
}

foreign() {    # prints a reason and returns 0 if anyone outside the campaign is on .33
  local p who_out new
  for p in $(fuser /dev/tenstorrent/* 2>/dev/null); do
    p=${p//[!0-9]/}; [ -n "$p" ] || continue
    bzg_proc "$p" && continue
    echo "foreign chip holder pid $p (user $(stat -c %U /proc/$p 2>/dev/null)): \
$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-120)"; return 0
  done
  who_out=$(who); [ -n "$who_out" ] && { echo "login: $who_out"; return 0; }
  new=$(tail -n +$(($CLAIM_N0 + 1)) $CLAIM | grep -E '\.33\b|host 33\b|galaxy-33|-33\b' | grep -v mthuening)
  [ -n "$new" ] && { echo "claim: $new"; return 0; }
  return 1
}
