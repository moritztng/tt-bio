#!/bin/bash
# S5 marginal, measured against what main actually runs.
#
# atom_mod is already in BH_LEVERS_NORMAL on main, so toggling the lever compares this tree against
# no atom_mod at all and credits S5 with v1's win too. This compares the two trees: one card, one
# benchlock hold, processes alternating main, ours, ours, main so a drift cannot look like an effect.
WT=/home/ttuser/.coworker/wt/bzx-s5-rebase
REF=/home/ttuser/bzx-s5-mainref
OUT=$WT/perf/bzx_diffusion/out/s5_crosstree
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
QUADS=${QUADS:-4}
cd "$WT" || exit 1

if [ "${1:-}" = --inner ]; then
  export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-s5-rebase
  unset TT_BIO_LEVERS
  t0=$SECONDS
  while :; do
    nf=0
    for p in $(pgrep -f 'python.*(fold_ab512|tt_baseline|protenix|boltz|opendde|esmfold|openfold|xmodel_ab)'); do
      case "$(cat /proc/$p/comm 2>/dev/null)" in python*) nf=$((nf+1));; esac
    done
    l=$(cut -d' ' -f1 /proc/loadavg)
    if [ "$nf" -eq 0 ] && awk -v a="$l" 'BEGIN{exit !(a+0 <= 2.5)}'; then break; fi
    if [ $((SECONDS-t0)) -ge 10800 ]; then echo "ABORT $(date -u +%FT%TZ): box never went quiet (folds=$nf load=$l)"; exit 75; fi
    echo "waiting $(date -u +%FT%TZ): foreign folds=$nf load=$l"
    sleep 120
  done
  echo "quiet after $((SECONDS-t0)) s $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg)"
  rm -rf "$OUT"; mkdir -p "$OUT"
  rc=0
  for q in $(seq 1 $QUADS); do
    for arm in main ours ours main; do
      [ "$arm" = main ] && tree=$REF || tree=$WT
      PYTHONPATH="$tree" timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$tree"         --size 512 --target cdk2x2 --trace --repeat 3 --label s5x_${q}_${arm}         --out "$OUT/${q}_${arm}_$(date +%s%N).json" || rc=1
    done
  done
  "$PY" - <<'PY'
import glob, json, statistics as st
arms = {'main': [], 'ours': []}
clk = []
for f in sorted(glob.glob('/home/ttuser/.coworker/wt/bzx-s5-rebase/perf/bzx_diffusion/out/s5_crosstree/*.json')):
    d = json.load(open(f))
    arm = 'main' if '_main_' in f else 'ours'
    for fold in d['folds']:
        arms[arm].append(fold['fold_s'])
        clk.append(fold['aiclk']['median'])
    print(arm, [round(x, 3) for x in [fold['fold_s'] for fold in d['folds']]], d['folds'][0]['cif_sha256'])
for a, v in arms.items():
    print(a, 'n', len(v), 'median', round(st.median(v), 3), 'mean', round(st.fmean(v), 3))
if arms['main'] and arms['ours']:
    print('ours - main median_s', round(st.median(arms['ours']) - st.median(arms['main']), 3),
          'AICLK median', st.median(clk))
PY
  echo "crosstree rc=$rc $(date -u +%FT%TZ)"
  [ "$rc" -eq 0 ] && date -u +%FT%TZ > "$OUT/../s5_crosstree.done"
  exit $rc
fi

echo "crosstree queued $(date -u +%FT%TZ)"
BENCHLOCK_WAIT_S=21600 BENCHLOCK_LOAD_WAIT_S=10800 "$BL" bzx-s5-rebase -- bash "$WT/perf/bzx_diffusion/run_s5_crosstree.sh" --inner
echo "crosstree done rc=$? $(date -u +%FT%TZ)"
