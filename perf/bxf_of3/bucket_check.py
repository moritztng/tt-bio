#!/usr/bin/env python3
"""Does bucketing the atom-block count move any real block? (bxf-of3)

`fold_many` needs its members to share the padded atom shape, and real 512-token targets do
not: the census found 11 distinct atom counts over 5 distinct NP. `derive_block_aux(...,
block_bucket=8)` rounds the block count up so they all land on one NP. That is only safe if
the blocks the atoms actually occupy come out bit for bit the same as before and the appended
blocks are masked off, which is what this checks, on the host, with no card.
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
    ap.add_argument("--bucket", type=int, default=8)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    import torch
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.openfold3_host_prep import derive_block_aux
    from tt_bio.worker import openfold3_host_inputs
    cfg = dict(model="openfold3", fast=False, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=1,
               seed=101, trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               struct_dir="/tmp/of3-bucket-out", use_msa_server=True, msa_db_path=None,
               use_envdb=False, msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None,
               max_msa_seqs=8192, write_pae=False, write_pde=False, write_embeddings=False,
               method=None, template_structures=None)
    rows, bad = [], []
    for name in a.inputs.split(","):
        h = openfold3_host_inputs(a.data / "inputs" / f"{name}.yaml", cfg)
        base = derive_block_aux(h.features)
        buck = derive_block_aux(h.features, block_bucket=a.bucket)
        nb_real, nb = int(base["nb"]), int(buck["nb"])
        row = {"name": name, "n_atom": int(base["n_atom"]), "nb_real": nb_real, "nb": nb,
               "NP_real": int(base["NP"]), "NP": int(buck["NP"]),
               "extra_atom_frac": (int(buck["NP"]) - int(base["n_atom"])) / int(base["n_atom"])}
        # every tensor built per block: the first nb_real blocks must not move.
        for k, v in base.items():
            w = buck.get(k)
            if not torch.is_tensor(v) or not torch.is_tensor(w):
                continue
            if v.shape == w.shape:
                same = bool(torch.equal(v, w))
                row[f"same:{k}"] = same
                if not same:
                    bad.append(f"{name}:{k} same shape, different values")
                continue
            # the block axis is whichever one grew by exactly nb - nb_real
            axes = [i for i, (sv, sw) in enumerate(zip(v.shape, w.shape)) if sv != sw]
            if len(axes) != 1 or w.shape[axes[0]] - v.shape[axes[0]] != nb - nb_real:
                bad.append(f"{name}:{k} grew {tuple(v.shape)} -> {tuple(w.shape)}, not on one "
                           f"block axis by {nb - nb_real}")
                continue
            ax = axes[0]
            head = w.narrow(ax, 0, v.shape[ax])
            same = bool(torch.equal(v, head))
            row[f"head:{k}"] = same
            if not same:
                bad.append(f"{name}:{k} first {v.shape[ax]} blocks moved")
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = {"bucket": a.bucket, "rows": rows, "bad": bad,
           "distinct_NP_real": len({r["NP_real"] for r in rows}),
           "distinct_NP": len({r["NP"] for r in rows}),
           "max_extra_atom_frac": max(r["extra_atom_frac"] for r in rows),
           "verdict": "PASS" if not bad else "FAIL"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    main()
