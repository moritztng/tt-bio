# Shared .33 pod watch (charter state/bzg/CHARTER.md). A BZG row is not foreign to another BZG row: every row
# runs under /home/ttuser/bzg, and a sibling's chip reset is `tt-smi -r <chips>` with cwd /home/ttuser/bzg/<row>
# (bzg-orchestrator 2026-12-16T12:25Z), whose cmdline is the tt-smi venv path. Match on cwd as well as cmdline,
# or a sibling's reset reads as an intruder and kills our arms (it did at 12:19:56Z).
CLAIM=${CLAIM:-/mnt/tt-data/pod_lock/claim}

bzg_proc() {   # 0 if pid $1 belongs to the BZG campaign (any row)
  local p=$1
  [ "$(stat -c %U /proc/$p 2>/dev/null)" = ttuser ] || return 1
  tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q /home/ttuser/bzg && return 0
  # tt-smi itself is campaign tooling wherever it was started from: a ttuser `tt-smi -ls` run from the home
  # directory (a health check) holds every /dev/tenstorrent node for a second and otherwise reads as an
  # intruder; it stopped this row's whole fan-out at 15:08Z. A real intruder still shows up as a login or a
  # .33 claim line, which the other two legs of foreign() check.
  case "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" in *tt-smi*) return 0 ;; esac
  case "$(readlink /proc/$p/cwd 2>/dev/null)" in /home/ttuser/bzg*) return 0 ;; esac
  return 1
}

foreign() {    # prints a reason and returns 0 if anyone outside the campaign is on .33
  local p who_out new
  for p in $(fuser /dev/tenstorrent/* 2>/dev/null); do
    p=${p//[!0-9]/}; [ -n "$p" ] || continue
    bzg_proc "$p" && continue
    echo "foreign chip holder pid $p: $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-120)"; return 0
  done
  who_out=$(who); [ -n "$who_out" ] && { echo "login: $who_out"; return 0; }
  new=$(tail -n +$((${CLAIM_N0:-0} + 1)) $CLAIM | grep -E '\.33\b|host 33\b|galaxy-33|-33\b' | grep -v mthuening)
  [ -n "$new" ] && { echo "claim: $new"; return 0; }
  return 1
}
