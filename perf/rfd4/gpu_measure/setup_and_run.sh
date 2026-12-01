#!/bin/bash
# Runs ON the rented vast.ai GPU box (H100 or B200) to measure upstream RFD4-Proteina `bioir`.
#   bash setup_and_run.sh <h100|b200> <cap_h>
# Writes all outputs to /root/rfn_gpu/ (synced back continuously by launch_vast.sh).
set -u

PROFILE=${1:?usage: setup_and_run.sh <h100|b200> <cap_h>}
CAP_H=${2:-2}
T0=$(date +%s)
DEADLINE=$(python3 -c "print(int($T0 + $CAP_H*3600 - 480))")
B=/root/rfn_gpu
mkdir -p "$B"
cd /root/rfn_work || exit 1

say() { echo "$(date -u +%FT%TZ) setup_and_run[$PROFILE]: $*"; }

# --- 1. Install upstream RFD4-Proteina + bionemo-ir >= 0.2.2 --------------------------------------
if [ ! -f "$B/SETUP-DONE" ]; then
  {
    # System libs required by Open Babel (pybel) and Triton CUDA driver shim on nvidia/cuda:13.0.1
    apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      libxrender1 libxext6 libsm6 python3.12-dev git curl

    if [ ! -d /root/rfd4 ]; then
      git clone --depth 1 https://github.com/RosettaCommons/RFD4-Proteina /root/rfd4
    fi
    git -C /root/rfd4 rev-parse HEAD > "$B/rfd4_sha.txt"

    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="/root/.local/bin:/root/.cargo/bin:$PATH"
    if command -v uv >/dev/null; then
      uv venv --python 3.12 --seed /opt/rfd4-venv
      # Install upstream with CUDA 13 extras + pin bionemo-ir==0.2.1 (0.2.2 renamed
      # RFProteinaSamplingConfig -> RFProteinaSimulationConfig, breaking upstream bioir_full.py;
      # 0.2.1 is the exact runtime NVIDIA measured on 2026-11-03).
      uv pip install --python /opt/rfd4-venv/bin/python -e "/root/rfd4[all-cuda13]" "bionemo-ir==0.2.1"
    else
      apt-get update -qq && apt-get install -y -qq python3.12-venv
      python3 -m venv /opt/rfd4-venv
      /opt/rfd4-venv/bin/python -m pip install -U pip
      /opt/rfd4-venv/bin/python -m pip install -e "/root/rfd4[all-cuda13]" "bionemo-ir==0.2.1"
    fi
  } > "$B/setup.log" 2>&1 || {
    say "setup FAILED"
    tail -40 "$B/setup.log"
    echo "setup failed" > "$B/SWEEP-FAILED"
    exit 2
  }
  echo ok > "$B/SETUP-DONE"
fi
say "setup done in $(( $(date +%s) - T0 ))s"

PY=/opt/rfd4-venv/bin/python

# --- 2. Pre-flight import + CUDA + BioIR + Triton gate (seconds, fails fast) ----------------------
if ! $PY - > "$B/import-gate.log" 2>&1 <<'PY'; then
import importlib.metadata
import torch
from atomworks.io.utils.io_utils import to_cif_file
from openbabel import pybel
import rfd4_proteina
from rfproteina.datapipes.collate import collate_batch
from rfproteina.generate import (
    _adopt_train_path_length_search_cutoff,
    get_dataset_from_cfg,
    load_ckpt_n_configure_inference,
    setup_run_compile,
)
from rfproteina.nn.bioir_full import _features, initialize_full_bioir, require_bioir

assert len(pybel.informats) > 10, f"openbabel loaded only {len(pybel.informats)} formats"
assert torch.cuda.is_available(), "no CUDA device"
require_bioir()
# Verify Triton kernel JIT works
torch.compile(lambda x: (x * 2).relu().sum())(torch.randn(256, 256, device="cuda")).item()

print(
    f"OK gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} "
    f"cuda={torch.version.cuda} bionemo-ir={importlib.metadata.version('bionemo-ir')} "
    f"rfd4={importlib.metadata.version('rfd4-proteina')} formats={len(pybel.informats)}"
)
PY
  say "IMPORT GATE FAILED"
  tail -30 "$B/import-gate.log"
  echo "import gate failed" > "$B/SWEEP-FAILED"
  exit 3
fi
say "import gate: $(tail -1 "$B/import-gate.log")"

# --- 3. Census & 1 Hz nvidia-smi telemetry logger -------------------------------------------------
$PY -m pip freeze > "$B/pip-freeze.txt" 2>&1
nvidia-smi -q > "$B/nvidia-smi-q.txt" 2>&1
{
  uname -a
  echo "nproc=$(nproc)"
  cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
  free -g
  df -h /
} > "$B/census.txt" 2>&1

nohup nvidia-smi \
  --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,utilization.memory,memory.used \
  --format=csv,noheader -l 1 >> "$B/smi.csv" 2>&1 &
echo $! > "$B/smi.pid"

CIF=/root/rfn_work/5o45_cropped.cif.zst
RUN=/root/rfn_work/run_sweep.py

check_deadline() {
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    say "deadline reached, stopping remaining phases cleanly"
    return 1
  fi
  return 0
}

# --- 4. Profile-specific measurement sweeps -------------------------------------------------------
if [ "$PROFILE" = "h100" ]; then
  say "Phase 1: H100 bioir 352 batch climb (both 180+185 at b1/b2/b4+peak, e2e on all)"
  $PY "$RUN" --mode bioir --cif "$CIF" --out "$B" \
    --sizes 352 --batches 1,2,4,8,16,32,64 \
    --both-schedules-batches 1,2,4 --e2e-batches all \
    --warm 5 --e2e-warm 3 --stop-on-plateau > "$B/phase1_bioir_352.log" 2>&1 || true

  if check_deadline; then
    say "Phase 2: H100 MPS x2 at 352 b4 (180 passes)"
    $PY "$RUN" --mode mps --cif "$CIF" --out "$B" \
      --sizes 352 --batches 4 --workers 2 --schedule 180 --warm 5 > "$B/phase2_mps_352_b4.log" 2>&1 || true
  fi

  if check_deadline; then
    say "Phase 3: H100 oss_torch_compile control at 352 b4 (180 passes)"
    $PY "$RUN" --mode compile --cif "$CIF" --out "$B" \
      --sizes 352 --batches 4 --warm 3 > "$B/phase3_compile_352_b4.log" 2>&1 || true
  fi

elif [ "$PROFILE" = "b200" ]; then
  # Run each size in its own subprocess so VRAM fragmentation never leaks across sizes.
  for SZ in 128 256 352 512; do
    check_deadline || break
    say "Phase 1 ($SZ): B200 bioir batch climb (cuda_graph_max_tokens=511)"
    BATCHES="1,2,4,8,16,32,64,128,256"
    [ "$SZ" = "512" ] && BATCHES="1,2,4,8,16,32,64"
    $PY "$RUN" --mode bioir --cif "$CIF" --out "$B" \
      --sizes "$SZ" --batches "$BATCHES" \
      --both-schedules-batches 1,2,4 --e2e-batches 4 \
      --cuda-graph-max-tokens 511 --warm 5 --e2e-warm 3 --stop-on-plateau \
      > "$B/phase1_bioir_${SZ}.log" 2>&1 || true
  done

  if check_deadline; then
    say "Phase 2: B200 bioir 512 with cuda_graph_max_tokens=512 (test CUDA graphs at 512)"
    $PY "$RUN" --mode bioir --cif "$CIF" --out "$B" \
      --sizes 512 --batches 1,2,4,8,16,32,64 \
      --both-schedules-batches 4 --e2e-batches 4 \
      --cuda-graph-max-tokens 512 --warm 5 --e2e-warm 3 --stop-on-plateau \
      > "$B/phase2_bioir_512_graph.log" 2>&1 || true
  fi

  if check_deadline; then
    say "Phase 3a: B200 MPS x2 at 128 b4 (180 passes)"
    $PY "$RUN" --mode mps --cif "$CIF" --out "$B" \
      --sizes 128 --batches 4 --workers 2 --schedule 180 --warm 5 > "$B/phase3_mps_128_w2_b4.log" 2>&1 || true
  fi
  if check_deadline; then
    say "Phase 3b: B200 MPS x4 at 128 b4 (180 passes)"
    $PY "$RUN" --mode mps --cif "$CIF" --out "$B" \
      --sizes 128 --batches 4 --workers 4 --schedule 180 --warm 5 > "$B/phase3_mps_128_w4_b4.log" 2>&1 || true
  fi
  if check_deadline; then
    say "Phase 3c: B200 MPS x2 at 128 b32 (180 passes)"
    $PY "$RUN" --mode mps --cif "$CIF" --out "$B" \
      --sizes 128 --batches 32 --workers 2 --schedule 180 --warm 5 > "$B/phase3_mps_128_w2_b32.log" 2>&1 || true
  fi
  if check_deadline; then
    say "Phase 3d: B200 MPS x2 at 256 b4 (180 passes)"
    $PY "$RUN" --mode mps --cif "$CIF" --out "$B" \
      --sizes 256 --batches 4 --workers 2 --schedule 180 --warm 5 > "$B/phase3_mps_256_w2_b4.log" 2>&1 || true
  fi

  # Phase 4: oss_torch_compile control at winning batch of 128 and 512
  if check_deadline; then
    WIN128=$($PY - <<'PY'
import json
best_b, best_dps = 32, 0.0
try:
    for line in open("/root/rfn_gpu/cells.jsonl"):
        r = json.loads(line)
        if r.get("mode") == "bioir" and r.get("status") == "OK" and r.get("size") == 128 and r.get("schedule") == "180":
            if r["fwd_dps"] > best_dps:
                best_dps, best_b = r["fwd_dps"], r["batch"]
except Exception:
    pass
print(best_b)
PY
)
    say "Phase 4a: B200 oss_torch_compile control at 128 b${WIN128}"
    $PY "$RUN" --mode compile --cif "$CIF" --out "$B" \
      --sizes 128 --batches "$WIN128" --warm 3 > "$B/phase4_compile_128.log" 2>&1 || true
  fi
  if check_deadline; then
    WIN512=$($PY - <<'PY'
import json
best_b, best_dps = 16, 0.0
try:
    for line in open("/root/rfn_gpu/cells.jsonl"):
        r = json.loads(line)
        if r.get("mode") == "bioir" and r.get("status") == "OK" and r.get("size") == 512 and r.get("schedule") == "180":
            if r["fwd_dps"] > best_dps:
                best_dps, best_b = r["fwd_dps"], r["batch"]
except Exception:
    pass
print(best_b)
PY
)
    say "Phase 4b: B200 oss_torch_compile control at 512 b${WIN512}"
    $PY "$RUN" --mode compile --cif "$CIF" --out "$B" \
      --sizes 512 --batches "$WIN512" --warm 3 > "$B/phase4_compile_512.log" 2>&1 || true
  fi
else
  say "unknown profile: $PROFILE"
  echo "unknown profile" > "$B/SWEEP-FAILED"
  exit 1
fi

# --- 5. Verify at least one valid warm bioir cell was recorded ------------------------------------
OK_COUNT=$($PY - <<'PY'
import json
n = 0
try:
    for line in open("/root/rfn_gpu/cells.jsonl"):
        r = json.loads(line)
        if r.get("mode") == "bioir" and r.get("status") == "OK" and r.get("fwd_dps", 0) > 0:
            n += 1
except Exception:
    pass
print(n)
PY
)
say "valid bioir cells recorded: $OK_COUNT"
if [ "${OK_COUNT:-0}" -eq 0 ]; then
  echo "0 valid bioir cells" > "$B/SWEEP-FAILED"
  exit 4
fi

echo done > "$B/SWEEP-DONE"
say "SWEEP-DONE in $(( $(date +%s) - T0 ))s ($OK_COUNT bioir cells)"
