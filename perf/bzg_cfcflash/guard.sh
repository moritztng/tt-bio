#!/bin/bash
# BZG foreign-use guard for .33: FOREIGN:<reason> lines + exit 1 on any foreign chip holder, login, or .33 claim
# after ours; else CLEAN, exit 0. Ours = cwd or cmdline under /home/ttuser/bzg.
rc=0
for p in $(fuser /dev/tenstorrent/* 2>/dev/null); do
  cwd=$(readlink /proc/$p/cwd 2>/dev/null); cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  case "$cwd $cmd" in *"/home/ttuser/bzg"*) ;; *) echo "FOREIGN:chip pid $p cwd=$cwd cmd=${cmd:0:120}"; rc=1;; esac
done
w=$(who); [ -n "$w" ] && { echo "FOREIGN:login $w"; rc=1; }
C=/mnt/tt-data/pod_lock/claim
n=$(grep -n 'mthuening (Moritz Thuening, TT-Bio): CLAIM host .33' $C | tail -1 | cut -d: -f1)
m=$(tail -n +$((n+1)) $C | grep -v mthuening | sed -E 's/^\[?[0-9T:Z.-]+\]? //' | grep -E '\.33\b|u13-33|\b(host|hosts|glx|galaxy)[- ]?33\b|all (pod )?hosts|every host')
[ -n "$m" ] && { echo "$m" | sed "s/^/FOREIGN:claim /"; rc=1; }
[ $rc = 0 ] && echo CLEAN
exit $rc
