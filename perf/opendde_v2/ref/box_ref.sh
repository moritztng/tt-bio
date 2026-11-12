#!/bin/bash
# Runs ON a rented NVIDIA box for row opendde-v2-ref (D-ko-56). CONFIDENTIAL. End-to-end goldens only, fp32, torch
# triangle kernels, TF32 off, same harness/inputs/seeds/upstream defaults as the CPU reference on qb2.
# Driven by kfg_session.sh (BOX=box_ref.sh): markers in /root/kc/kfg (SETUP-DONE, KFG-DONE | KFG-FAILED).
# Needs /root/kc/qinputs (pushed by qb2 from ~/conf/opendde-v2/refgpu/inputs): ckpt/, upstream.tar, ref/, common/,
# MANIFEST.sha256. JOBS="feature[@ckpt]:seed[%bf16] ..." picks the jobs; a job whose e2e .pt exists is skipped (resumable).
# Every path mirrors qb2's (/home/ttuser/conf/opendde-v2/...), so the records' paths are the ones the goldens land at.
set -u
B=/root/kc/kfg; Q=/root/kc/qinputs; K=/home/ttuser/conf/opendde-v2; GOLD=$B/ref/goldens-cuda
VENV=/opt/kref-venv; mkdir -p $B $GOLD; cd /root/kc
say(){ echo "$(date -u +%FT%TZ) box_ref: $*"; }
fail(){ say "FAILED: $1"; echo "$1" > $B/KFG-FAILED; exit 3; }
nohup nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,utilization.gpu,memory.used --format=csv,noheader -l 5 \
  >> $B/smi.csv 2>&1 &
python3 -c 'import ctypes,sys
c=ctypes.CDLL("libcuda.so.1"); v=ctypes.c_int()
sys.exit(0 if c.cuInit(0)==0 and c.cuDriverGetVersion(ctypes.byref(v))==0 and v.value>=13020 else 1)' || fail "driver cannot run cuda 13.2"

if [ ! -f $B/SETUP-DONE ]; then
  {
    apt-get update -qq && apt-get install -y -qq --no-install-recommends python3.12-dev build-essential libgomp1 \
      libxrender1 libxext6 libsm6 libgl1 libglib2.0-0
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=$PATH:/root/.local/bin
    for n in $(seq 120); do [ -f /root/kc/QINPUTS-DONE ] && break; sleep 30; done
    [ -f /root/kc/QINPUTS-DONE ] || { echo "qinputs never arrived"; exit 1; }
    (cd $Q && sha256sum --quiet -c MANIFEST.sha256) || exit 1
    mkdir -p $K/drop $K/upstream $K/ref/root && chmod 700 /home/ttuser $K
    ln -sfn $Q/ckpt/opendde_v2_rc_bf16.pt $K/drop/opendde_v2_rc_bf16.pt
    ln -sfn $Q/ckpt/opendde_v2_co_rc_bf16.pt $K/drop/opendde_v2_co_rc_bf16.pt
    [ -d $K/upstream/OpenDDE-beta-opendde-v2-release-rc ] || tar -xf $Q/upstream.tar -C $K/upstream
    for d in harness inputs tools; do ln -sfn $Q/ref/$d $K/ref/$d; done
    ln -sfn $Q/ref/search_database $K/ref/root/search_database; ln -sfn $Q/common $K/ref/root/common
    ln -sfn $GOLD $K/ref/goldens-cuda
    [ -x $VENV/bin/python ] || uv venv -q --python 3.12 --seed $VENV
    # Non-editable like the CPU env; torch 2.15.0 is pinned by the drop, cu132 build; no [gpu] extra (the
    # reference runs the torch triangle kernels, cuEquivariance is the fair-gpu row's arm).
    VIRTUAL_ENV=$VENV uv pip install -q --torch-backend cu132 "$K/upstream/OpenDDE-beta-opendde-v2-release-rc"
  } > $B/setup.log 2>&1 || fail "setup (tail $B/setup.log)"
  echo ok > $B/SETUP-DONE
fi
$VENV/bin/python -m pip freeze > $GOLD/freeze-cuda.txt 2>&1; sha256sum $GOLD/freeze-cuda.txt > $GOLD/freeze-cuda.sha256
{ nvidia-smi --query-gpu=name,driver_version,power.limit,memory.total --format=csv; nproc; } > $GOLD/census.txt 2>&1

for j in ${JOBS:?JOBS unset}; do
  d=fp32 sfx=; [ "${j#*%}" != "$j" ] && { d=${j#*%} sfx=_${j#*%}; j=${j%\%*}; }
  tag=${j%%:*} s=${j##*:} f=${j%%[@:]*} c=rc; [ "$tag" = "$f" ] || c=${tag#*@}
  [ -f $GOLD/$tag/e2e_seed$s$sfx.pt ] && { say "skip $tag s$s$sfx"; continue; }
  say "start $tag s$s$sfx"
  (cd $K/ref && HOME=/home/ttuser OPENDDE_ROOT_DIR=$K/ref/root LAYERNORM_TYPE=torch timeout 7200 $VENV/bin/python -I \
    harness/capture.py --device cuda --no-modules --feature $f --seed $s --ckpt $c --dtype $d --out $K/ref/goldens-cuda) \
    > $B/$tag.s$s$sfx.log 2>&1
  say "end $tag s$s$sfx rc=$? $(grep -o 'modules fired, [0-9]* s' $B/$tag.s$s$sfx.log)"
done
rm -rf $K/drop $Q/ckpt
echo ok > $B/KFG-DONE
