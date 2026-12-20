#!/usr/bin/env python3
"""Verify candidate padding on 9LV4 (555 tok / 4320 atoms -> 576 / 4608):
1. Poison invariance: TT_BIO_TOKEN_PAD_POISON=0 vs 100 must yield bit-identical CIF SHA-256.
2. CA-RMSD (Kabsch-aligned, Angstrom) between base (daf1655638) and candidate (poison=0).
"""
import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _ca_coords(cif_path: Path) -> np.ndarray:
    """Extract CA (x, y, z) coordinates from an mmCIF file."""
    cols = []
    coords = []
    in_atom = False
    for line in cif_path.read_text().splitlines():
        s = line.strip()
        if s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            in_atom = True
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            parts = s.split()
            if len(parts) < len(cols):
                continue
            row = dict(zip(cols, parts))
            if row.get("label_atom_id", "").strip('"') == "CA":
                coords.append([float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"])])
        elif in_atom and s.startswith("#"):
            in_atom = False
    return np.asarray(coords, dtype=np.float64)


def _kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    assert P.shape == Q.shape and P.ndim == 2 and P.shape[1] == 3, f"shape mismatch {P.shape} vs {Q.shape}"
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    diff = (Pc @ R.T) - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _run_one(py: str, tree: Path, model: str, data: Path, target: str, out_dir: Path, poison: float | None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tree)
    if poison is not None:
        env["TT_BIO_TOKEN_PAD_POISON"] = str(poison)
        env["TT_BIO_PROTENIX_PAD_POISON"] = str(poison)
    else:
        env.pop("TT_BIO_TOKEN_PAD_POISON", None)
        env.pop("TT_BIO_PROTENIX_PAD_POISON", None)
    code = f"""
import base64, hashlib, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, {str(tree)!r})
import torch; torch.set_grad_enabled(False)
import ttnn
import tt_bio.main as M
import tt_bio.tenstorrent as T
from tt_bio import esmfold2 as _E, worker as W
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
st.bind_run("poison-check", dict(cfg, fast=fast))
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
    "cifs": [str(c) for c in cifs],
    "digests": [hashlib.sha256(c.read_bytes()).hexdigest()[:16] for c in cifs],
}}))
"""
    p = subprocess.run([py, "-c", code], env=env, capture_output=True, text=True, check=True)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:"):])
    raise RuntimeError(f"no RESULT line:\n{p.stdout}\n{p.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", default="/home/ttuser/bzg/env/bin/python3")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--target", default="9LV4")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix=f"poison-{a.model}-"))
    r_base = _run_one(a.py, a.base, a.model, a.data, a.target, work / "base" / "out", None)
    r_p0 = _run_one(a.py, a.cand, a.model, a.data, a.target, work / "p0" / "out", 0.0)
    r_p100 = _run_one(a.py, a.cand, a.model, a.data, a.target, work / "p100" / "out", 100.0)

    ca_base = _ca_coords(Path(r_base["cifs"][0]))
    ca_p0 = _ca_coords(Path(r_p0["cifs"][0]))
    ca_p100 = _ca_coords(Path(r_p100["cifs"][0]))

    rec = {
        "model": a.model,
        "target": a.target,
        "base_digests": r_base["digests"],
        "p0_digests": r_p0["digests"],
        "p100_digests": r_p100["digests"],
        "poison_bit_exact": r_p0["digests"] == r_p100["digests"],
        "base_vs_p0_ca_rmsd_A": round(_kabsch_rmsd(ca_base, ca_p0), 6),
        "p0_vs_p100_ca_rmsd_A": round(_kabsch_rmsd(ca_p0, ca_p100), 6),
        "n_ca": int(ca_base.shape[0]),
        "plddt_base": r_base["plddt"],
        "plddt_p0": r_p0["plddt"],
        "plddt_p100": r_p100["plddt"],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
