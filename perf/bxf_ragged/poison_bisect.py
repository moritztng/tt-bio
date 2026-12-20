#!/usr/bin/env python3
"""Stage-by-stage poison bisect (TT_BIO_TOKEN_PAD_POISON=0 vs 100) on 9LV4 for Mol-1 / OpenDDE v2."""
import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _run_one(py: str, tree: Path, model: str, data: Path, target: str, out_dir: Path, poison: float):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tree)
    env["TT_BIO_TOKEN_PAD_POISON"] = str(poison)
    env["TT_BIO_PROTENIX_PAD_POISON"] = str(poison)
    code = f"""
import base64, hashlib, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, {str(tree)!r})
import numpy as np
import torch; torch.set_grad_enabled(False)
import ttnn
import tt_bio.main as M
import tt_bio.tenstorrent as T
from tt_bio import esmfold2 as _E, worker as W, protenix as PX

def _sha(t):
    if isinstance(t, ttnn.Tensor):
        t = torch.Tensor(ttnn.to_torch(t))
    arr = t.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16], list(arr.shape)

taps = {{}}

orig_trunk_stage = PX.Protenix._trunk_stage
def wrap_trunk_stage(self, *a, **k):
    res = orig_trunk_stage(self, *a, **k)
    fi = res["fi"]
    N, NT = fi["N"], fi["NT"]
    taps["s_inputs"] = _sha(res["s_inputs"][:NT])
    taps["c_l_real"] = _sha(res["c_l"][:N])
    nb_real = (N + 31) // 32
    taps["p_lm_real"] = _sha(res["p_lm"][:nb_real])
    st_t = torch.Tensor(ttnn.to_torch(res["s_trunk_tt"])).float()
    z_t = torch.Tensor(ttnn.to_torch(res["z_tt"])).float()
    Np = int(res["z_tt"].shape[1])
    taps["s_trunk_real"] = _sha(st_t.reshape(Np, -1)[:NT])
    taps["z_trunk_real"] = _sha(z_t.reshape(Np, Np, -1)[:NT, :NT])
    taps["N_NT_NA_Np"] = [N, NT, int(res["c_l"].shape[0]), Np]
    return res
PX.Protenix._trunk_stage = wrap_trunk_stage

orig_rollout = PX.DiffusionModule.rollout_device
def wrap_rollout(self, x, cond, n_step, draw, progress_fn=None):
    N_real = int(x.shape[1])
    nb_real = (N_real + 31) // 32
    taps["roll_x_in"] = _sha(x[:, :N_real])
    taps["roll_c_l_real"] = _sha(cond["c_l"][:N_real])
    taps["roll_p_lm_real"] = _sha(cond["p_lm"][:nb_real])
    if cond.get("dit_z") is not None and cond["dit_z"].is_allocated():
        dz = torch.Tensor(ttnn.to_torch(cond["dit_z"])).float()
        Np = int(cond["dit_z"].shape[1])
        NT_r = taps["N_NT_NA_Np"][1] if {model!r} == "mol1" else None
        if NT_r is not None:
            taps["roll_dit_z_real"] = _sha(dz.reshape(Np, Np, -1)[:NT_r, :NT_r])
    out = orig_rollout(self, x, cond, n_step, draw, progress_fn=progress_fn)
    taps["roll_out_real"] = _sha(out[:, :N_real])
    return out
PX.DiffusionModule.rollout_device = wrap_rollout

class _Stop(Exception): pass
got = {{}}
def grab(*a, **k):
    got["p"] = a[1] if isinstance(a[0], str) else a[0]
    raise _Stop
M._dispatch_run = grab; M._dispatch_to_controller = grab
data = Path({str(data)!r}); target = {target!r}
try:
    M.cli.main(["predict", str(data / "inputs" / f"{{target}}.yaml"), "--model", {model!r},
                "--diffusion_samples", "1", "--accelerator", "tenstorrent", "--output_format", "cif",
                "--msa_dir", str(data / "msa"), "--msa_cache_only", "--out_dir", tempfile.mkdtemp()],
               standalone_mode=False)
except _Stop:
    pass
cfg = dict(got["p"]["config"])
fast = bool(cfg.get("fast"))
noop = lambda *a, **k: None
_E.set_progress(noop)
W._ensure_local_artifacts(cfg)
st = W._WorkerState("tenstorrent")
st.load_model(dict(cfg, fast=fast))
st.bind_run("poison-bisect", dict(cfg, fast=fast))
st.pfn = noop
out_dir = Path({str(out_dir)!r}); out_dir.mkdir(parents=True, exist_ok=True)
job = {{"id": target, "name": f"{{target}}.yaml",
        "input_b64": base64.b64encode((data / "inputs" / f"{{target}}.yaml").read_bytes()).decode()}}
p = W.stage_input(job, out_dir.parent / job["name"])
fin = st.fold_one(p, dict(cfg, fast=fast, struct_dir=str(out_dir), job_id=target))
ttnn.synchronize_device(T.get_device())
res = fin()
met = res[0] if isinstance(res, tuple) else {{}}
cifs = sorted(out_dir.rglob("*.cif"))
print("RESULT:" + json.dumps({{
    "plddt": met.get("complex_plddt", met.get("plddt")),
    "digests": [hashlib.sha256(c.read_bytes()).hexdigest()[:16] for c in cifs],
    "taps": taps,
}}))
"""
    p = subprocess.run([py, "-c", code], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}\nSTDOUT:\n{p.stdout[-4000:]}\nSTDERR:\n{p.stderr[-4000:]}")
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:"):])
    raise RuntimeError(f"no RESULT line:\n{p.stdout}\n{p.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", default="/home/ttuser/bzg/env/bin/python3")
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--target", default="9LV4")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix=f"bisect-{a.model}-"))
    r0 = _run_one(a.py, a.tree, a.model, a.data, a.target, work / "p0" / "out", 0.0)
    r1 = _run_one(a.py, a.tree, a.model, a.data, a.target, work / "p100" / "out", 100.0)
    diff = {}
    for k in sorted(set(r0["taps"]) | set(r1["taps"])):
        v0, v1 = r0["taps"].get(k), r1["taps"].get(k)
        diff[k] = {"p0": v0, "p100": v1, "same": v0 == v1}
    rec = {
        "model": a.model,
        "tree": str(a.tree),
        "target": a.target,
        "digests_same": r0["digests"] == r1["digests"],
        "p0_digests": r0["digests"],
        "p100_digests": r1["digests"],
        "plddt_p0": r0["plddt"],
        "plddt_p100": r1["plddt"],
        "taps": diff,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
