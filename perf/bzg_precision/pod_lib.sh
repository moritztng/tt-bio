# Shared .33 pod watch (charter state/bzg/CHARTER.md). A BZG row is not foreign to another BZG row: every row
# runs under /home/ttuser/bzg, and a sibling's chip reset is `tt-smi -r <chips>` with cwd /home/ttuser/bzg/<row>
# (bzg-orchestrator 2026-12-16T12:25Z), whose cmdline is the tt-smi venv path. Match on cwd as well as cmdline,
# or a sibling's reset reads as an intruder and kills our arms (it did at 12:19:56Z).
CLAIM=${CLAIM:-/mnt/tt-data/pod_lock/claim}

bzg_proc() {   # 0 if pid $1, or any process it descends from, belongs to the BZG campaign (any row)
  local p=$1 n
  for n in 1 2 3 4 5 6 7 8; do       # a row's reset runs as flock -> bash -c -> tt-smi, cwd anywhere
    [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null || return 1
    [ "$(stat -c %U /proc/$p 2>/dev/null)" = ttuser ] || return 1
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q /home/ttuser/bzg && return 0
    case "$(readlink /proc/$p/cwd 2>/dev/null)" in /home/ttuser/bzg*) return 0 ;; esac
    p=$(awk '{print $4}' /proc/$p/stat 2>/dev/null)
  done
  return 1
}

# A holder that is gone again within PERSIST_S is not somebody working on the box: a sibling agent's one-shot
# `tt-smi -ls` over ssh (cwd ~, no BZG ancestor) stopped a timing leg at 14:45:30Z. Re-checking after 40 s keeps
# the charter's stop-within-60-s and lets a seconds-long query pass.
PERSIST_S=${PERSIST_S:-40}

foreign() {    # prints a reason and returns 0 if anyone outside the campaign is on .33
  local p who_out new
  local cand=()
  for p in $(fuser /dev/tenstorrent/* 2>/dev/null); do
    p=${p//[!0-9]/}; [ -n "$p" ] || continue
    bzg_proc "$p" || cand+=("$p")
  done
  if [ ${#cand[@]} -gt 0 ]; then
    sleep $PERSIST_S
    for p in "${cand[@]}"; do
      [ -e /proc/$p ] && fuser /dev/tenstorrent/* 2>/dev/null | tr -s ' ' '\n' | tr -cd '0-9\n' | grep -qx "$p" || continue
      echo "foreign chip holder pid $p (held > ${PERSIST_S} s): $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-120)"
      return 0
    done
  fi
  who_out=$(who); [ -n "$who_out" ] && { echo "login: $who_out"; return 0; }
  new=$(tail -n +$((${CLAIM_N0:-0} + 1)) $CLAIM | grep -E '\.33\b|host 33\b|galaxy-33|-33\b' | grep -v mthuening)
  [ -n "$new" ] && { echo "claim: $new"; return 0; }
  return 1
}
