"""Size OpenFold3's host inputs for a cross-process prefetch: featurize time, tensor bytes, pickle cost.

No card. Runs openfold3_host_inputs on the served 512-token targets exactly as the serving path
does (msa cache only) and prices what shipping the result from a child process would cost.

  python perf/bxf_of3/hostsize.py --tree $WT --inputs 9TH6_512,9W89_512 [--fast]
"""
import argparse, json, os, pickle, sys, tempfile, time
from pathlib import Path


def nbytes(x, seen=None):
    import numpy as np, torch
    seen = set() if seen is None else seen
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    if isinstance(x, np.ndarray):
        return x.nbytes
    if isinstance(x, dict):
        return sum(nbytes(v, seen) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(nbytes(v, seen) for v in x)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.tree.resolve()))
    import torch
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import openfold3_host_inputs, _ensure_local_artifacts
    _E.set_progress(lambda *x, **k: None)
    work = Path(tempfile.mkdtemp(prefix="of3-hostsize-"))
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=1, seed=101,
               trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir=str(work / "out"),
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    rows = []
    for n in a.inputs.split(","):
        p = a.data / "inputs" / f"{n}.yaml"
        ts = []
        for _ in range(2):                       # second call is the warm one a served queue sees
            t0 = time.perf_counter()
            h = openfold3_host_inputs(p, dict(cfg, job_id=n))
            ts.append(time.perf_counter() - t0)
        parts = {k: nbytes(getattr(h, k)) for k in ("features", "msa_feat", "aux", "template_feat", "relpos")}
        t0 = time.perf_counter(); blob = pickle.dumps(h, protocol=5); td = time.perf_counter() - t0
        t0 = time.perf_counter(); pickle.loads(blob); tl = time.perf_counter() - t0
        mf = h.msa_feat
        r = {"target": n, "featurize_s": [round(t, 3) for t in ts], "tensor_mb": round(sum(parts.values()) / 2**20, 1),
             "parts_mb": {k: round(v / 2**20, 2) for k, v in parts.items()},
             "msa_feat": [list(getattr(mf, "shape", ())), str(getattr(mf, "dtype", type(mf)))],
             "pickle_mb": round(len(blob) / 2**20, 1), "dumps_s": round(td, 3), "loads_s": round(tl, 3)}
        rows.append(r)
        print(json.dumps(r), flush=True)
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
