#!/bin/bash
# The charter's shared-box guard, as a command that answers CLEAN or DIRTY and says why.
# Runs on .33. DIRTY means: an interactive login that is not ours, or a claim line naming this host from
# someone else. A chip-process count alone is not dirty -- those are this campaign's own rows.
set -u
ME=ttuser
HOST=$(hostname)
bad=""
w=$(who | grep -v "^$ME " | wc -l)
[ "$w" -gt 0 ] && bad="$bad foreign-login"
# Claim lines for THIS host only; other rows of the pod (tt-galaxy-*) are not ours to police.
tailc=$(tail -40 /mnt/tt-data/pod_lock/claim 2>/dev/null | grep -i -- "$HOST\|u13-33" | grep -v mthuening | tail -3)
[ -n "$tailc" ] && bad="$bad foreign-claim"
echo "$(date -u +%FT%TZ) procs=$(fuser /dev/tenstorrent/* 2>/dev/null | wc -w) logins=$(who | wc -l) load=$(cut -d' ' -f1 /proc/loadavg)"
if [ -n "$bad" ]; then
  echo "DIRTY:$bad"
  [ -n "$tailc" ] && echo "$tailc"
  exit 3
fi
echo "CLEAN"
