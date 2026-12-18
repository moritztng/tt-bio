#!/usr/bin/env python3
"""Does bucketing the atom blocks move the structure? (bxf-of3)

The gate the orchestrator put in front of pricing the bucket: one target, one seed, folded
unbucketed and bucketed in the same process on the same card, compared digit for digit. The
claim the bucket rests on is that the pad blocks are masked out of the atom path, which is a
correctness claim, so it is proved as one. If the coordinate digest moves, the pad is leaking
and the bucket is a defect, not a lever.

Prints both arms' coordinate sha256, pLDDT and max per-atom deviation. Untimed: no clock is
sampled and no wall is reported, because this is not a perf read.

Usage: TT_VISIBLE_DEVICES=<chip> ... python3 perf/bxf_of3/bucket_digest.py \
         --tree <wt> --data ~/spd-data --target 28VJ_512 --out x.json [--fast] [--steps N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--target", required=True)
    ap.add_argument("--bucket", type=int, default=8)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    import torch
    from tt_bio import esmfold2 as _E
    from tt_bio import tenstorrent as T
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.openfold3_fold import kabsch_rmsd
    from tt_bio.worker import (_ensure_local_artifacts, _WorkerState, openfold3_device_fold,
                               openfold3_host_inputs)

    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    steps = a.steps or _resolve_sampling_steps(None, "openfold3")
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=steps, diffusion_samples=1, seed=101, trace=False,
               msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir="/tmp/of3-bd-out",
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None,
               single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-bucket-digest", cfg)
    state.pfn = noop
    path = a.data / "inputs" / f"{a.target}.yaml"

    rec = {"tree": str(tree), "fast": a.fast, "steps": steps, "target": a.target,
           "bucket": a.bucket, "host": os.uname().nodename,
           "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": {}}
    coords = {}
    for name, bucket in (("plain", None), ("bucketed", a.bucket)):
        host = openfold3_host_inputs(path, cfg, model_name="openfold3",
                                     levers=tuple(getattr(state.model, "_levers", ())),
                                     block_bucket=bucket)
        res = openfold3_device_fold(state.model, host, sampling_steps=steps,
                                    diffusion_samples=1, distogram=False, progress_fn=noop)
        x = res.samples[0].double()
        coords[name] = x
        c = res.confidence[0] if res.confidence else {}
        rec["arms"][name] = {
            "nb": int(host.aux["nb"]), "NP": int(host.aux["NP"]),
            "n_atom": int(host.aux["n_atom"]),
            "sha256": hashlib.sha256(x.float().numpy().tobytes()).hexdigest()[:32],
            "plddt": repr(float(c["plddt"])) if "plddt" in c else None,
            "ptm": repr(float(c["ptm"])) if "ptm" in c else None,
        }
        print(json.dumps({name: rec["arms"][name]}), flush=True)
    xa, xb = coords["plain"], coords["bucketed"]
    rec["same_digest"] = rec["arms"]["plain"]["sha256"] == rec["arms"]["bucketed"]["sha256"]
    rec["same_plddt"] = rec["arms"]["plain"]["plddt"] == rec["arms"]["bucketed"]["plddt"]
    # The max per-atom deviation is on UNALIGNED coordinates and is not comparable to the
    # 0.60 A kill bar or the 1.84 A seed floor, which are aligned RMSDs. Both are reported, and
    # only the aligned one is read against a bar.
    same_shape = xa.shape == xb.shape
    rec["max_dev_A_unaligned"] = float((xa - xb).norm(dim=-1).max()) if same_shape else None
    rec["aligned_rmsd_A"] = float(kabsch_rmsd(xa.float(), xb.float())) if same_shape else None
    rec["kill_bar_A"] = 0.60
    rec["seed_floor_A"] = 1.84
    rec["verdict"] = "PASS" if (rec["same_digest"] and rec["same_plddt"]) else "MOVED"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "arms"}))


if __name__ == "__main__":
    main()
