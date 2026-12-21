#!/bin/bash
# rfn-wh-bmm-res: D-rfn-252 single-chip 3-pair alternating ABBA at 336 b4 on .108/.103 lend pool.
# Base: origin/main WH defaults (TT_BIO_LEVERS unset, trimul_bres_wh_dram off).
# Cand: +trimul_bres_wh_dram (opt-in lever using WH_DRAM_CFG or --cfg-json override).
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-bmm-res
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
TAG=${ABBA_TAG:-abba_v1}
OUT=$R/out/$TAG
CFG_JSON=${CFG_JSON:-}
mkdir -p "$OUT" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/abba.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

run_one() {  # tag arm seed tmo
  local tag=$1 arm=$2 seed=$3 tmo=$4
  local d="$OUT/$tag"
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  unset TT_BIO_LEVERS
  local cfg_arg=()
  if [ "$arm" = "cand" ]; then
    export TT_BIO_LEVERS="+trimul_bres_wh_dram"
    [ -n "$CFG_JSON" ] && cfg_arg=(--cfg-json "$CFG_JSON")
  fi
  say "RUN $tag chip=$CHIP arm=$arm seed=$seed env=$(env | grep '^TT_BIO_' | sort | tr '\n' ' ') cfg=$CFG_JSON"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_bmm_res/run_fair_with_cfg.py" "${cfg_arg[@]}" \
      --spec "$S336" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch 4 --batches 1 \
      --max-attempts 1 --seed "$seed" --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

pair_abba() {  # pair_name a1 a2
  local p=$1 a1=$2 a2=$3
  local d1="$OUT/abba_${p}_${a1}" d2="$OUT/abba_${p}_${a2}"
  if [ -f "$d1/done" ] && [ -f "$d2/done" ] && cmp -s "$d1/chip" "$d2/chip"; then
    say "SKIP abba_$p (done same chip)"
    return 0
  fi
  local cdir="$OUT/abba_by_chip/${p}_c${CHIP}"
  mkdir -p "$cdir"
  local c1="$cdir/${a1}" c2="$cdir/${a2}"
  if [ -f "$c1/done" ]; then
    say "SKIP abba_${p}_${a1} (done chip=$CHIP)"
  else
    run_one "abba_by_chip/${p}_c${CHIP}/${a1}" "$a1" 1000 600 || exit $?
  fi
  if [ -f "$c2/done" ]; then
    say "SKIP abba_${p}_${a2} (done chip=$CHIP)"
  else
    run_one "abba_by_chip/${p}_c${CHIP}/${a2}" "$a2" 1000 600 || exit $?
  fi
  if [ -f "$c1/done" ] && [ -f "$c2/done" ]; then
    rm -rf "$d1" "$d2"
    cp -a "$c1" "$d1"
    cp -a "$c2" "$d2"
    say "DONE abba_$p (chip=$CHIP)"
  fi
}

pair_abba p1 base cand
pair_abba p2 cand base
pair_abba p3 base cand

touch "$OUT/ALL_DONE"
say "ALL_DONE"
