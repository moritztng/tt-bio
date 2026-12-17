#!/bin/bash
# Inner leg for run_s5_rebase_ab.sh (re-pointed 2026-12-17T07:40Z): card 2 (this launch's grant, card 0
# is the precision grade's) and wait, still holding benchlock, until no foreign fold is alive and the
# box is quiet, instead of proceeding co-tenanted when benchlock's load wait lapses.
WT=/home/ttuser/.coworker/wt/bzx-s5-rebase
export CARD=2
t0=$SECONDS
while :; do
  # count only real python processes: stale `bash -c` shells on this box quote these words in argv
  nf=0
  for p in $(pgrep -f 'python.*(fold_ab512|tt_baseline|protenix|boltz|opendde|esmfold|openfold)'); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python*) nf=$((nf+1));; esac
  done
  l=$(cut -d" " -f1 /proc/loadavg)
  if [ "$nf" -eq 0 ] && awk -v a="$l" 'BEGIN{exit !(a+0 <= 2.5)}'; then break; fi
  if [ $((SECONDS-t0)) -ge 12600 ]; then echo "ABORT $(date -u +%FT%TZ): box never went quiet (folds=$nf load=$l)"; exit 75; fi
  echo "inner2 $(date -u +%FT%TZ): waiting, foreign folds=$nf load=$l"
  sleep 60
done
echo "inner2 $(date -u +%FT%TZ): quiet after $((SECONDS-t0)) s, running legs on card $CARD"
exec bash "$WT/perf/bzx_diffusion/run_s5_rebase_ab.sh" --inner2
