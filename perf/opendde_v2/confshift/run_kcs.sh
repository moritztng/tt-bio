#!/usr/bin/env bash
# OpenDDE v2 confidence-shift matched-draw arms (injsite/sitecustomize.py: replay upstream MSA rows, inject a stage input): one fold per plan line, sequential on one qb2 chip, under a book.py window.
#   bash run.sh PLAN OUT CHIP OWNER
# PLAN lines: "LABEL CASE SEED LEVERS CACHE" (LEVERS: TT_BIO_LEVERS spec, "ship" = the model's own set; CACHE: a
# --trunk_cache dir, "-" for none). A cache dir holding an entry for the fold's key makes the fold read that trunk
# instead of computing it, which is how upstream trunk tensors are injected. Writes OUT/LABEL/{log,rc,aiclk.log,results}
# and skips labels already at rc=0. Engine tree: $TT_BIO_TREE.
set -uo pipefail
PLAN=$(realpath "${1:?plan}"); OUT=$(mkdir -p "${2:?out}" && cd "$2" && pwd); CHIP=${3:?chip}; OWNER=${4:?owner}
K=$HOME/conf/opendde-v2; IN=$HOME/mol1-quality/inputs
TREE=${TT_BIO_TREE:?engine tree}; export PYTHONPATH=$TREE
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz PATH=$K/ref/tools/kalign/build/src:$PATH
BIN=$K/ttbio-venv/bin/tt-bio
umask 077
until python3 ~/spd/feed/book.py active "$CHIP" 2>/dev/null | tr ' ' '\n' | grep -qx "$OWNER"; do
  python3 ~/spd/feed/book.py list | grep -q "^.* $OWNER " || { echo "$(date -u +%FT%TZ) no booking"; exit 1; }
  sleep 60
done
exec 9> "$HOME/spd_qb2_chip$CHIP.lock"; flock -w 1800 9 || { echo "chip $CHIP flock held"; exit 3; }
while read -r label case seed levers cache mode; do
  [[ -z "$label" || "$label" == \#* ]] && continue
  d=$OUT/$label; [ -f "$d/rc" ] && grep -q "rc=0" "$d/rc" && continue
  python3 ~/spd/feed/book.py active "$CHIP" | tr ' ' '\n' | grep -qx "$OWNER" || { echo "window over"; exit 0; }
  rm -rf "$d"; mkdir -p "$d"; git -C "$TREE" rev-parse HEAD > "$d/code_sha"; 
  env=(); [ "$levers" = ship ] || env=(TT_BIO_LEVERS="$levers")
  C=/home/ttuser/conf/opendde-v2/confshift; kcs=(KCS_TAPS=${KCS_TAPS_FILE:-$C/up_8c5h_s42_rows/taps_seed42.pt} KCS_LOG=$d/kcs.jsonl PYTHONPATH=$C/injsite:$TREE)
  case "${mode:--}" in
    replay) env+=("${kcs[@]}" KCS_REPLAY=1);;
    pfin) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=pf_in);;
    msain) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=msa_in);;
    replay_hifi) env+=("${kcs[@]}" KCS_REPLAY=1 TT_BIO_TRIATT_SDPA_HIFI_AB=all);;
    replay_rne) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=- OPENDDE_V2_RNE_ADD=1 OPENDDE_V2_RNE_DIR=/home/ttuser/conf/opendde-v2/confshift/bin TT_BIO_PAIR_INPLACE=0 TT_BIO_TRANSITION_ADD_ROWS=0);;
    replay_rne_hifi) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=- OPENDDE_V2_RNE_ADD=1 OPENDDE_V2_RNE_DIR=/home/ttuser/conf/opendde-v2/confshift/bin TT_BIO_PAIR_INPLACE=0 TT_BIO_TRANSITION_ADD_ROWS=0 TT_BIO_TRIATT_SDPA_HIFI_AB=all);;
    fixrows) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=- KCS_STATS=1 PYTHONPATH=$C/injsite:$C/headtree);;  # branch fix tree (qb2 headtree: this branch, RNE pair residuals)
    fixenv:*) IFS=, read -ra kv <<< "${mode#fixenv:}"
              env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=- KCS_STATS=1 PYTHONPATH=$C/injsite:$C/headtree "${kv[@]}");;  # fix tree + VAR=val,...
    tree:*) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=- PYTHONPATH=$C/injsite:$C/${mode#tree:});;  # matched draws on tree $C/<dir>
    plain:*) env+=(PYTHONPATH=$C/${mode#plain:});;  # a plain fold on tree $C/<dir> (own MSA draw)
    plainoff:*) env+=(PYTHONPATH=$C/${mode#plainoff:} TT_BIO_PAIR_RNE_ADD=0);;  # the same with every pair-RNE path off
    host:*) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT=- KCS_HOSTOP="${mode#host:}" KCS_HOST_THREADS=6 KCS_CKPT=$K/drop/opendde_v2_rc_bf16.pt
              KCS_UPSITE=$K/ref/venv/lib/python3.12/site-packages OPENDDE_ROOT_DIR=$K/ref/root);;  # upstream fp32 z ops on the host
    inj:*) env+=("${kcs[@]}" KCS_REPLAY=1 KCS_INJECT="${mode#inj:}");;  # e.g. inj:pf_out@3, inj:- = replay + per-cycle log
  esac
  tc=(); [ "${cache:--}" = - ] || tc=(--trunk_cache "$cache")
  ( while :; do echo "$(date -u +%T) $(cat /sys/class/tenstorrent/tenstorrent!$CHIP/tt_aiclk 2>/dev/null)"; sleep 1; done ) \
    > "$d/aiclk.log" & clk=$!
  ( cd "$IN" && exec env "${env[@]}" TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:opendde-v2-confshift \
      setsid timeout 3600 $BIN predict "$case.json" --model opendde-v2 --seed "$seed" --out_dir "$d/results" \
      --diffusion_samples 5 --checkpoint "$K/drop/opendde_v2_rc_bf16.pt" "${tc[@]}" ) > "$d/log" 2>&1 &
  pg=$!; wait $pg; rc=$?; kill -KILL -- -$pg 2>/dev/null; kill $clk 2>/dev/null
  echo "rc=$rc" > "$d/rc"; echo "$(date -u +%FT%TZ) $label rc=$rc"
done < "$PLAN"
echo ALL-DONE
