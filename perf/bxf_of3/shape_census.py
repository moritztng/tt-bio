#!/usr/bin/env python3
"""What shapes do real 512-token targets actually bring? (bxf-of3)

`fold_many` needs its members to share n_atom and n_token. Token count is bucketed, atom count
is not, so this reads the four numbers that decide whether a batch of distinct targets can go
down one trajectory as the code stands, or needs the atom axis bucketed to a common NP first.
Host only: no card, no device context.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import openfold3_host_inputs
    cfg = dict(model="openfold3", fast=False, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=1,
               seed=101, trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               struct_dir="/tmp/of3-shape-out", use_msa_server=True, msa_db_path=None,
               use_envdb=False, msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None,
               max_msa_seqs=8192, write_pae=False, write_pde=False, write_embeddings=False,
               method=None, template_structures=None)
    rows = []
    for name in a.inputs.split(","):
        h = openfold3_host_inputs(a.data / "inputs" / f"{name}.yaml", cfg)
        rows.append({"name": name, "n_atom": int(h.aux["n_atom"]), "n_token": int(h.aux["n_token"]),
                     "NP": int(h.aux["NP"]), "nb": int(h.aux["nb"])})
        print(rows[-1], flush=True)
    out = {"rows": rows,
           "distinct_n_atom": len({r["n_atom"] for r in rows}),
           "distinct_n_token": len({r["n_token"] for r in rows}),
           "distinct_NP": len({r["NP"] for r in rows}),
           "distinct_nb": len({r["nb"] for r in rows})}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    main()
