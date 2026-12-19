#!/usr/bin/env python3
"""Which host feature shapes still differ between served targets? (bxf-of3, host only, no card)

`program_cache_for` keys the ttnn program cache on `input_shapes(host.features)` plus the sample and
step counts, and clears the whole cache whenever that signature changes. So the question "does a
served queue still recompile on every fold" is answered on the HOST, by shape, with no device open:
if every target's signature is equal, the clear never fires.

Reads the same env levers the serving path reads (`OF3_ATOM_BUCKET`, `OF3_ATOM_PAD_NP`,
`OF3_MSA_ROW_BUCKET`), so an arm is set the way a fold would set it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.tenstorrent import input_shapes
    from tt_bio.worker import openfold3_host_inputs
    cfg = dict(model="openfold3", fast=False, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=1,
               seed=101, trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               struct_dir="/tmp/of3-sig-out", use_msa_server=True, msa_db_path=None,
               use_envdb=False, msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None,
               max_msa_seqs=8192, write_pae=False, write_pde=False, write_embeddings=False,
               method=None, template_structures=None)
    env = {k: os.environ.get(k) for k in ("OF3_ATOM_BUCKET", "OF3_ATOM_PAD_NP", "OF3_MSA_ROW_BUCKET")}
    sigs, rows = {}, []
    for name in a.inputs.split(","):
        h = openfold3_host_inputs(a.data / "inputs" / f"{name}.yaml", cfg)
        sig = dict(input_shapes(h.features))
        sigs[name] = sig
        rows.append({"name": name, "n_atom": int(h.aux["n_atom"]), "n_token": int(h.aux["n_token"]),
                     "NP": int(h.aux["NP"]), "nb": int(h.aux["nb"]),
                     "msa_rows": int(h.msa_feat.shape[0]) if hasattr(h.msa_feat, "shape") else None,
                     "n_keys": len(sig)})
        print(rows[-1], flush=True)
    names = list(sigs)
    ref = sigs[names[0]]
    varying = {k: [str(sigs[n].get(k)) for n in names]
               for k in ref if any(sigs[n].get(k) != ref[k] for n in names)}
    missing = {n: sorted(set(sigs[n]) ^ set(ref)) for n in names if set(sigs[n]) != set(ref)}
    res = {"env": env, "targets": rows, "n_distinct_signatures": len({json.dumps(sorted(s.items()), default=str) for s in sigs.values()}),
           "varying_keys": varying, "key_set_differences": missing}
    print(json.dumps({k: v for k, v in res.items() if k != "targets"}, indent=1, default=str), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
