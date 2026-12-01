#!/bin/bash
# Runs ON the rented B200 for opendde-v2-fair-gpu (state/opendde-v2/PROTOCOL.md). Markers in /root/kc/kfg:
# SETUP-DONE, BURN, GATE-DONE, ARMS-DONE, CLIMB-DONE, REF-DONE, KFG-DONE | KFG-FAILED. Every arm writes rc-<arm>;
# a rerun skips an arm whose rc is 0, so a relaunch after a dropped ssh resumes.
# PHASES=ref (env) runs setup + reference outputs only, on any NVIDIA card: no burn gate, no timed arm, since a
# reference structure does not depend on clocks. PHASES=quality: setup + quality tier B only. Default PHASES=all.
# PHASES=timing: burn gate, import gate and the arms only (no climb, no references), for a short credit-bound session;
# PHASES=climb: burn gate, import gate, the ARMS at K=1 and the batch climb on this box (no references).
# ARMS=a,b and SIZES=k256_5sak,k512_9fm7 (input stems) narrow it, in that order. MARGIN_S: deadline slack (1200 s).
# Needs /root/kc/qinputs (pushed by qb2): inputs/ (frozen, INDEX.json), drop.zip, ckpt/opendde_v2_rc_bf16.pt, MANIFEST.sha256
set -u
CAP_H=${1:-9}; T0=$(date +%s); DEADLINE=$(python3 -c "print(int($T0 + $CAP_H*3600 - ${MARGIN_S:-1200}))")
B=/root/kc/kfg; Q=/root/kc/qinputs; I=$Q/inputs; SRC=/root/opendde-v2/src; CK=/root/opendde-v2/ckpt/opendde_v2_rc_bf16.pt
VENV=/opt/kfg-venv; PY="$VENV/bin/python -I"; mkdir -p $B; cd /root/kc
export OPENDDE_ROOT_DIR=/root/opendde-v2/data PATH=$PATH:/root/.local/bin KFG_SESSION=${KFG_SESSION:-kfg-b200}
PHASES=${PHASES:-all}; TIMED=0; case $PHASES in all|timing|climb) TIMED=1;; esac; REFS=0; case $PHASES in all|ref) REFS=1;; esac
export KFG_GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) vast:$(cut -d' ' -f1 /root/kc/instance 2>/dev/null)"
say(){ echo "$(date -u +%FT%TZ) box_kfg: $*"; }
fail(){ say "FAILED: $1"; echo "$1" > $B/KFG-FAILED; exit 3; }
left(){ [ $(date +%s) -lt $DEADLINE ]; }
pkill -f "query-gpu=timestamp" 2>/dev/null
# one GPU only: on a multi-GPU box an unfiltered query interleaves idle GPUs into every window
SMI_GPU=${CUDA_VISIBLE_DEVICES:-0}; SMI_GPU=${SMI_GPU%%,*}
nohup nvidia-smi -i "${SMI_GPU:-0}" --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,utilization.memory,clocks_event_reasons.active,memory.used \
  --format=csv,noheader -l 1 >> $B/smi.csv 2>&1 &
python3 -c 'import ctypes,sys
c=ctypes.CDLL("libcuda.so.1"); v=ctypes.c_int()
sys.exit(0 if c.cuInit(0)==0 and c.cuDriverGetVersion(ctypes.byref(v))==0 and v.value>=13020 else 1)' || fail "driver cannot run cuda 13.2"

if [ ! -f $B/SETUP-DONE ]; then
  {
    apt-get update -qq && apt-get install -y -qq --no-install-recommends git wget unzip python3.12-dev build-essential \
      ninja-build libxrender1 libxext6 libsm6 libgl1 libglib2.0-0 kalign hmmer
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    for n in $(seq 120); do [ -f /root/kc/QINPUTS-DONE ] && break; sleep 30; done
    [ -f /root/kc/QINPUTS-DONE ] || { echo "qinputs never arrived"; exit 1; }
    (cd $Q && sha256sum -c MANIFEST.sha256)
    mkdir -p /root/opendde-v2/ckpt && chmod 700 /root/opendde-v2 && ln -sf $Q/ckpt/opendde_v2_rc_bf16.pt $CK
    [ -d $SRC ] || { mkdir -p /root/opendde-v2/unz && unzip -q $Q/drop.zip -d /root/opendde-v2/unz && mv "$(dirname "$(find /root/opendde-v2/unz -name pyproject.toml | head -1)")" $SRC; }
    [ -x $VENV/bin/python ] || uv venv -q --python 3.12 --seed $VENV
    # The drop pins torch==2.15.0 (CUDA 13.2 in its Dockerfile; pytorch ships 2.15.0 only as cu132/cu134) and cuEquivariance 0.13 cu13 in [gpu].
    VIRTUAL_ENV=$VENV uv pip install -q --torch-backend cu132 -e "$SRC[gpu]" ninja
  } > $B/setup.log 2>&1 || fail "setup (tail $B/setup.log)"
  if [ $TIMED = 1 ] && [ ! -f $B/BURN ]; then $VENV/bin/python /root/kc/burn_gate.py > $B/burn.log 2>&1; rc=$?
    echo $rc > $B/BURN; [ $rc -eq 0 ] || fail "burn gate ($(tail -1 $B/burn.log))"; fi
  # --skip-model: the drop's checkpoint URL is not public (404); the frozen checkpoint is passed by path instead.
  (cd $SRC && bash scripts/download_opendde_data.sh --skip-search-database --skip-model) >> $B/setup.log 2>&1 || fail "data (tail $B/setup.log)"
  echo ok > $B/SETUP-DONE
fi
[ $TIMED = 0 ] || grep -q '^0$' $B/BURN || fail "burn gate ($(tail -1 $B/burn.log))"
say "setup done after $(( $(date +%s) - T0 ))s"
$VENV/bin/python -m pip freeze > $B/pip-freeze.txt 2>&1; nvidia-smi -q > $B/nvidia-smi-q.txt 2>&1
{ uname -a; nproc; lscpu | grep 'Model name'; free -g; df -h /; nvidia-smi --query-gpu=name,driver_version,power.limit,memory.total --format=csv; } > $B/census.txt 2>&1
(cd $I && python3 -c 'import json,hashlib,sys
bad=[p for p,h in json.load(open("INDEX.json"))["files"].items() if hashlib.sha256(open(p,"rb").read()).hexdigest()!=h]
sys.exit("input hash mismatch: %s" % bad if bad else 0)') || fail "inputs hash"
GATED="$I/k256_5sak.json $I/k512_9fm7.json $I/k1024_7wux.json"; ALL="$GATED $I/show_5sak.json"

run(){ # run <arm> <k> <warm> <inputs...> -- <kfg_fold flags>; env LN=fast_layernorm optional
  local arm=$1 k=$2 w=$3; shift 3; local ins=(); while [ "$1" != -- ]; do ins+=("$1"); shift; done; shift
  local tag=$arm-k$k${SUFFIX:-}; [ "$(cat $B/rc-$tag 2>/dev/null)" = 0 ] && return 0; left || return 9
  rm -rf $B/$tag; LAYERNORM_TYPE=${LN:-torch} timeout 14400 $PY /root/kc/kfg_fold.py --src $SRC --ckpt $CK --arm $arm --k $k \
    --warm $w --out $B/$tag --inputs "${ins[@]}" "$@" > $B/$tag.log 2>&1; local rc=$?; echo $rc > $B/rc-$tag
  cat $B/$tag/runs.jsonl >> $B/runs.jsonl 2>/dev/null; say "$tag rc=$rc"; return $rc; }

if [ $TIMED = 1 ]; then
# Import gate: the default arm folds the 256 input once and writes 5 samples, or nothing is timed.
[ -f $B/GATE-DONE ] || { SUFFIX=-gate run gate 1 0 $I/k256_5sak.json -- || fail "import gate (tail $B/gate-k1-gate.log)"; echo ok > $B/GATE-DONE; }

declare -A ARGS=( [fp32-tf32-cueq]="" [fp32-tf32-torch]="--trimul torch --triatt torch" [bf16-cueq]="--dtype bf16"
  [bf16-cueq-fastln]="--dtype bf16" [fp32-tf32-cueq-fastln]="" [bf16-cueq-nofusion]="--dtype bf16 --no-fusion" )
ORDER="fp32-tf32-cueq bf16-cueq fp32-tf32-cueq-fastln bf16-cueq-fastln fp32-tf32-torch bf16-cueq-nofusion"
[ -n "${ARMS:-}" ] && ORDER=${ARMS//,/ }
[ -n "${SIZES:-}" ] && ALL=$(for n in ${SIZES//,/ }; do echo -n "$I/$n.json "; done)
for arm in $ORDER; do LN=torch; case $arm in *fastln) LN=fast_layernorm;; esac
  LN=$LN run $arm 1 5 $ALL -- ${ARGS[$arm]}; done
echo ok > $B/ARMS-DONE
fi

if [ $PHASES = all ] || [ $PHASES = climb ]; then

# Batch climb: per gated size, the two fastest K=1 arms double K until a rung fails or two rungs each buy < 2 %.
for inp in $GATED; do n=$(basename $inp .json)
  for arm in $(python3 - $B/runs.jsonl $n <<'P'
import json,sys,statistics as st,collections as c
r=c.defaultdict(list)
for l in open(sys.argv[1]):
    x=json.loads(l)
    if x.get("kind")=="warm" and x.get("input")==sys.argv[2] and x["k"]==1: r[x["arm"]].append(x["predictions"]/x["wall_s"])
print(" ".join(sorted((a for a in r if len(r[a])>=5), key=lambda a:-st.median(r[a]))[:2]))
P
); do LN=torch; case $arm in *fastln) LN=fast_layernorm;; esac
    prev=$(python3 -c "
import json,statistics as st
v=[x['predictions']/x['wall_s'] for x in map(json.loads,open('$B/runs.jsonl')) if x.get('kind')=='warm' and x.get('input')=='$n' and x['arm']=='$arm' and x['k']==1]
print(st.median(v))"); small=0
    for k in 2 4 8; do SUFFIX=-$n LN=$LN run $arm $k 5 $inp -- ${ARGS[$arm]} || break
      cur=$(python3 -c "
import json,statistics as st
v=[x['predictions']/x['wall_s'] for x in map(json.loads,open('$B/runs.jsonl')) if x.get('kind')=='warm' and x.get('input')=='$n' and x['arm']=='$arm' and x['k']==$k]
print(st.median(v) if len(v)>=5 else 0)")
      python3 -c "import sys;sys.exit(0 if $cur > $prev*1.02 else 1)" && small=0 || small=$((small+1))
      [ $small -ge 2 ] && break; python3 -c "import sys;sys.exit(0 if $cur > $prev else 1)" && prev=$cur
    done
  done
done
echo ok > $B/CLIMB-DONE
fi

# Untimed extra, after every timed rung so it cannot touch a clock window: upstream bf16 with atom confidence on each
# input in qinputs/extra (opendde-v2-features' precision floor for confidence_heads contact_probs), seed 0, no MSA.
[ $PHASES = climb ] && for f in $Q/extra/*.json; do [ -f "$f" ] || continue; n=$(basename $f .json)
  [ "$(cat $B/rc-extra-$n 2>/dev/null)" = 0 ] && continue; left || break
  (cd $Q/extra && timeout 1800 $VENV/bin/opendde pred -i $f -o $B/extra/$n --seeds 0 --use_msa false --dtype bf16 \
     --need_atom_confidence true --load_checkpoint_path $CK) > $B/extra-$n.log 2>&1; echo $? > $B/rc-extra-$n
  say "extra $n rc=$(cat $B/rc-extra-$n)"; done

# Quality tier B (PHASES=quality, opendde-v2-quality QUALITY-PLAN.md): the same CLI and recipe as the references on the
# FoldBench cases, arm gpu on CASES seeds and gpu_self on the self-test seeds, one process per GPU taking (case, arm)
# jobs in CASES order (interleaved sets, cheap first) through claim dirs. Needs $Q/quality = qb2 ~/mol1-quality/inputs
# + KCASES.json (OpenDDE v2 CASES.json); an optional DONE.txt ("<arm> <case>" lines) skips jobs already landed. SHARD=i/n keeps every n-th job for a split across boxes. Output is upstream's
# layout quality/arms/<arm>/<case>/seed_<s>/predictions/, which kq_grade.py reads.
if [ $PHASES = quality ]; then
  QI=$Q/quality; QB=$B/quality; mkdir -p $QB/arms; rm -rf $QB/.claim
  mapfile -t JOBS < <(python3 - $QI "${SHARD:-0/1}" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); i, n = map(int, sys.argv[2].split("/"))
idx, kc = json.loads((d / "INDEX.json").read_text()), json.loads((d / "KCASES.json").read_text())
flag = {"default": "", "use_msa_false": "--use_msa false", "use_template_true": "--use_template true",
        "use_rna_msa_true": "--use_rna_msa true", "ligand_as_smiles": "", "ligand_as_sdf_file": ""}  # ligand_as_*: in the input bytes
done = set(map(tuple, (l.split() for l in (d / "DONE.txt").read_text().splitlines()))) if (d / "DONE.txt").exists() else set()
jobs = []
for c in sorted(kc["paired"], key=lambda c: c["order"]):
    if c["id"] not in idx["cases"]:
        print(f"skip {c['id']}: no input ({str(idx.get('failed', {}).get(c['id'], '-')).strip().splitlines()[-1]})", file=sys.stderr); continue
    f = " ".join(flag[r] for r in idx.get("recipes", {}).get(c["id"], "default").split("+"))
    for arm, seeds in (("gpu", kc["seeds"]), ("gpu_self", kc["seeds_self_test"])):
        if (arm, idx["cases"][c["id"]][:-5]) in done: continue  # landed on qb2 by an earlier session
        jobs.append(f"{idx['cases'][c['id']]} {arm} {','.join(map(str, seeds))} {f}")
print("\n".join(j for k, j in enumerate(jobs) if k % n == i))
PY
  )
  say "quality: ${#JOBS[@]} jobs, shard ${SHARD:-0/1}"
  qworker(){ local g=$1 f arm seeds flags
    for job in "${JOBS[@]}"; do left || return 0
      read -r f arm seeds flags <<< "$job"; local n=${f%.json} d=$QB/.runs/$arm/${f%.json}
      [ "$(cat $d/rc 2>/dev/null)" = 0 ] && continue
      mkdir -p $QB/.claim/$arm $d; mkdir $QB/.claim/$arm/$n 2>/dev/null || continue
      (cd $QI && CUDA_VISIBLE_DEVICES=$g timeout 21600 $VENV/bin/opendde pred -i $f -o $QB/arms/$arm --seeds $seeds \
         --load_checkpoint_path $CK $flags) > $d/log 2>&1; echo $? > $d/rc
      say "quality gpu$g $arm $n rc=$(cat $d/rc)"
    done; }
  for g in $(nvidia-smi --query-gpu=index --format=csv,noheader); do qworker $g & done; wait
  ok=$(grep -lx 0 $QB/.runs/*/*/rc 2>/dev/null | wc -l); say "quality: $ok of ${#JOBS[@]} jobs rc=0"
  [ $ok -gt 0 ] || fail "no quality job finished"
  echo ok > $B/KFG-DONE; say "done after $(( $(date +%s) - T0 ))s"; exit 0
fi

# Reference outputs: the drop's default arm through its own CLI, seeds 101-106 (30 structures per job), on the gated
# inputs and every drop example that ships its MSAs. Seed floor = seeds 101 vs 102 of these, graded off the box.
[ $REFS = 1 ] && mkdir -p $B/ref
[ $REFS = 1 ] && for spec in "$I/k256_5sak.json:$I" "$I/k512_9fm7.json:$I" "$I/k1024_7wux.json:$I" "$I/show_5sak.json:$I" \
  "$SRC/examples/example.json:$SRC" "$SRC/examples/example_constraint_msa.json:$SRC" \
  "$SRC/examples/examples_with_template/example_9fm7.json:$SRC" "$SRC/examples/examples_with_rna_msa:$SRC"; do
  f=${spec%%:*} cwd=${spec#*:} n=$(basename $f .json); [ "$(cat $B/ref/rc-$n 2>/dev/null)" = 0 ] && continue; left || break
  extra=""; case $n in examples_with_rna_msa) extra="--use_rna_msa true";; esac
  # The installed `opendde` entry point, so the untrusted tree is never on sys.path by cwd.
  (cd $cwd && timeout 10800 $VENV/bin/opendde pred -i $f -o $B/ref/$n --seeds 101,102,103,104,105,106 \
     --load_checkpoint_path $CK $extra) > $B/ref/$n.log 2>&1; echo $? > $B/ref/rc-$n
done
[ $REFS = 1 ] && echo ok > $B/REF-DONE
[ $PHASES = ref ] && ! ls $B/ref/rc-* >/dev/null 2>&1 && fail "no reference job ran"
[ $PHASES = ref ] || grep -q '"kind": "warm"' $B/runs.jsonl || fail "no arm produced a warm batch"
echo ok > $B/KFG-DONE; say "done after $(( $(date +%s) - T0 ))s"
