#!/usr/bin/env bash
set -euo pipefail
WT=/home/ttuser/.coworker/wt/spd-regress-bgx-pxd
OUT="$WT/perf/spd-regress-bgx-pxd"
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=2
export TT_BIO_LEASE_CARDS=2
export TT_BIO_LEASE_HOLDER=worker:spd-regress-bgx-pxd

run_one() {
  local name="$1"; shift
  echo "=== [$(date -u +%FT%TZ)] START $name ==="
  timeout 900 "$PY" "$OUT/bisect_run.py" "$@" --out "$OUT/${name}.json" || echo "WARN: $name exited $?"
  echo "=== [$(date -u +%FT%TZ)] END $name ==="
}

# 1. BoltzGen live bisect on qb2 card 2 (p300, AICLK logged)
run_one qb2_bgx_HEAD           --model boltzgen --sha HEAD --repeat 4
run_one qb2_bgx_1bcf2a085      --model boltzgen --sha 1bcf2a085 --repeat 4
run_one qb2_bgx_1bcf2a085_prev --model boltzgen --sha 1bcf2a085^ --repeat 4

# 2. PXDesign clock-gating sanity check (e98e104df)
echo "=== [$(date -u +%FT%TZ)] START qb2_pxd_HEAD_nocg ==="
TT_BIO_BH_CLOCK_GATING=0 timeout 300 "$PY" "$OUT/bisect_run.py" --model pxdesign --sha HEAD --repeat 4 --out "$OUT/qb2_pxd_HEAD_nocg.json" || echo "WARN: qb2_pxd_HEAD_nocg exited $?"
echo "=== [$(date -u +%FT%TZ)] END qb2_pxd_HEAD_nocg ==="

# 3. PXDesign coordinate parity check: HEAD vs bit-exact/fused recentre stack
echo "=== [$(date -u +%FT%TZ)] START pxd_parity ==="
"$PY" - << "PY" > "$OUT/qb2_pxd_parity.json"
import json, yaml, torch
from pathlib import Path
import tt_bio.tenstorrent as T
from tt_bio.main import ensure_p300_mesh_descriptor, ensure_pxdesign_weights
from tt_bio.pxdesign.inputs import design_inputs_from_yaml
from tt_bio.pxdesign.model import ProtenixDesign
from tt_bio.pxdesign.write import write_design_cifs

torch.set_grad_enabled(False)
ensure_p300_mesh_descriptor()
spec = yaml.safe_load(Path("perf/pxdesign/targets/laczc_512_nomsa.yaml").read_text())
spec["target"]["file"] = str(Path("perf/pxdesign/targets") / Path(spec["target"]["file"]).name)
y = Path("/tmp/pxd_parity.yaml")
y.write_text(yaml.safe_dump(spec))
feats = design_inputs_from_yaml(y)
feats = {k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v) for k, v in feats.items()}
ckpt = str(ensure_pxdesign_weights(Path.home() / ".boltz"))
wdir = Path("/tmp/pxd_parity_cifs")
wdir.mkdir(parents=True, exist_ok=True)

m_base = ProtenixDesign.load_from_checkpoint(ckpt)
base_c, base_fit = {}, {}
for s in range(4):
    c = m_base.design(feats, n_step=400, n_sample=1, seed=s)
    rows = write_design_cifs(c, feats, wdir / f"base_{s}", stem="laczc_512")
    base_c[s] = c.clone()
    base_fit[s] = rows[0]["fit_rmsd"]

# Free base model tensors before building candidate
del m_base
cand_spec = "+dit_qkvf+dit_rec_k+dit_rec_g+dit_mask_mcast+dit_kv_res+dit_qbox+dit_q128+dit_mask_chain"
ck = torch.load(ckpt, map_location="cpu", weights_only=True)
dev = T.get_device()
import ttnn
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)
m_cand = ProtenixDesign(ProtenixDesign.design_state_dict(ck, ckpt), ckc, dev, levers=cand_spec)
out = {"cand_spec": cand_spec, "seeds": []}
for s in range(4):
    c = m_cand.design(feats, n_step=400, n_sample=1, seed=s)
    rows = write_design_cifs(c, feats, wdir / f"cand_{s}", stem="laczc_512")
    diff = (c - base_c[s]).float()
    rmsd = float(diff.pow(2).sum(-1).mean().sqrt())
    max_abs = float(diff.abs().max())
    out["seeds"].append({"seed": s, "rmsd_A": round(rmsd, 5), "max_abs_A": round(max_abs, 5),
                         "base_fit_rmsd": round(float(base_fit[s]), 4),
                         "cand_fit_rmsd": round(float(rows[0]["fit_rmsd"]), 4)})
print(json.dumps(out, indent=1))
T.cleanup()
PY
echo "=== [$(date -u +%FT%TZ)] END pxd_parity ==="
echo "=== [$(date -u +%FT%TZ)] ALL DONE ==="
