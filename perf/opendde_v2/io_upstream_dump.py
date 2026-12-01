"""Upstream input features for OpenDDE v2 I/O parity. Runs in a venv that has the drop's deps, with the drop first on
sys.path; writes one <job>.pt per job: {"feats": {name: tensor}, "dtypes": {...}} for tt-bio's side to compare.

  <venv>/bin/python -I perf/opendde_v2/io_upstream_dump.py DROP CASES.json OUTDIR [--use_msa] [--use_template]
"""
import json
import sys
from pathlib import Path


def main(drop, cases, out, *flags):
    sys.path.insert(0, drop)
    import torch
    from opendde.config.inference import build_inference_config
    from opendde.data.inference.featurizer import InferenceFeaturizer

    use_msa, use_tmpl = "--use_msa" in flags, "--use_template" in flags
    cfg = build_inference_config(arg_str=f"--use_msa {str(use_msa).lower()} --use_template {str(use_tmpl).lower()} "
                                         "--use_rna_msa false", model_name="opendde_v2")
    fz = InferenceFeaturizer(cfg)
    jobs = json.loads(Path(cases).read_text().replace("${DROP}", drop))
    Path(out).mkdir(parents=True, exist_ok=True)
    for job in jobs:
        data, _arr = fz.featurize(job)
        flat = {}
        for k, v in data["input_feature_dict"].items():
            if isinstance(v, dict):
                flat.update({f"{k}.{kk}": vv for kk, vv in v.items()})
            elif torch.is_tensor(v):
                flat[k] = v
        torch.save({"feats": flat, "job": job}, Path(out) / f"{job['name']}.pt")
        print(job["name"], len(flat), "features", data["N_token"], "tokens", data["N_atom"], "atoms")


if __name__ == "__main__":
    main(*sys.argv[1:])
