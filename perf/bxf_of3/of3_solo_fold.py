#!/usr/bin/env python3
"""Fold each target ALONE and keep the structure, so two processes can be compared afterwards.

bxf-of3, 2026-12-19. The batch probe compares two arms inside one process, which cannot see an axis
that lives in the process itself: the ttnn BUILD. qb2 carries two of them (a stock `0.68.0` cp312
wheel and the `0.68.0+bh.eth2` cp310 wheel the Galaxy runs, `_ttnn.so` md5 `1038d032` on both),
so the same card can fold the same target under each and the structures can be diffed with
`of3_cifcmp.py`.

One fold per target, width 1, which is the only width OpenFold3 ships at after the 12-19 ruling.

Usage: TT_VISIBLE_DEVICES=<card> TT_BIO_LEASE_CARDS=<card> TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
         python3 of3_solo_fold.py --tree <land tree> --data ~/spd-data \
           --targets 28VJ_512 9LLG_512 --fast --outdir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--samples", type=int, default=1,
                    help="diffusion samples; sample k draws seed+k, so sample 0 of an S-sample "
                         "fold must match a 1-sample fold at the same seed unless samples interfere")
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    import tt_bio
    if not str(Path(tt_bio.__file__).resolve()).startswith(str(tree)):
        raise SystemExit(f"tt_bio resolves to {tt_bio.__file__}, not {tree}")
    from tt_bio import esmfold2 as _E
    from tt_bio import tenstorrent as T
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts

    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    steps = a.steps or _resolve_sampling_steps(None, "openfold3")
    out = a.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=steps, diffusion_samples=a.samples, seed=a.seed, trace=False,
               msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir=str(out),
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None,
               single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-solo-build", cfg)
    state.pfn = noop

    rec = {"tree": str(tree), "fast": a.fast, "steps": steps, "seed": a.seed,
           "interpreter": sys.version.split()[0], "ttnn_file": None,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "levers_spec": a.levers, "samples": a.samples, "folds": []}
    try:
        import ttnn
        rec["ttnn_file"] = ttnn.__file__
        rec["ttnn_version"] = getattr(ttnn, "__version__", None)
    except Exception:
        pass

    for name in a.targets:
        d = out / name
        (d / "in").mkdir(parents=True, exist_ok=True)
        (d / "out").mkdir(parents=True, exist_ok=True)
        p = d / "in" / f"{name}.yaml"
        p.write_bytes((a.data / "inputs" / f"{name}.yaml").read_bytes())
        t0 = time.perf_counter()
        state.predict_many([p], dict(cfg, struct_dir=str(d / "out"), job_id=f"solo-{name}"))
        rec["folds"].append({"target": name, "wall_s_indicative": round(time.perf_counter() - t0, 3),
                             "cif": [str(f) for f in sorted((d / "out").rglob("*.cif"))]})

    (out / "solo.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
