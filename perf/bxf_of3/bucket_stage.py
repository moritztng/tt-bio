#!/usr/bin/env python3
"""Where does the atom-block bucket start changing numbers? (bxf-of3)

The 1-step digest already moved (5.06 A at 200 steps it was 27.4 A), and one step cannot
amplify anything, so the bucketed arm computes a different function somewhere. This walks the
atom path stage by stage, plain aux against bucketed aux, same target, and prints the first
stage whose numbers move:

  * `plm`  -- the host pair embedding, before any card work;
  * `ai`   -- the input atom encoder output, [n_token, 384], the first thing the trunk sees.

Both are compared over the REAL entries only (`ai` is token-sized, `plm` over its real blocks),
because the appended blocks are expected to differ -- they do not exist in the plain arm.

Usage: TT_VISIBLE_DEVICES=<chip> ... python3 perf/bxf_of3/bucket_stage.py \
         --tree <wt> --data ~/spd-data --target 28VJ_512 --out x.json [--fast]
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
    ap.add_argument("--target", required=True)
    ap.add_argument("--bucket", type=int, default=8)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--poison", action="store_true",
                    help="run the bucketed arm a second time with LARGE RANDOM values in the "
                         "appended blocks. If `ai` is bit-identical to the clean bucketed arm, "
                         "nothing in the pad reaches an answer and the plain-vs-bucketed gap "
                         "is reduction order, not a mask leak")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    import torch
    from tt_bio import esmfold2 as _E
    from tt_bio import tenstorrent as T
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.openfold3_host_prep import (input_atom_transformer, ref_atom_embed,
                                            run_input_atom_encoder)
    from tt_bio.openfold3_weights import _sub
    from tt_bio.worker import _ensure_local_artifacts, _WorkerState, openfold3_host_inputs

    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=1,
               seed=101, trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               struct_dir="/tmp/of3-bs-out", use_msa_server=True, msa_db_path=None,
               use_envdb=False, msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None,
               max_msa_seqs=8192, write_pae=False, write_pde=False, write_embeddings=False,
               method=None, template_structures=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-bucket-stage", cfg)
    state.pfn = noop
    model = state.model
    path = a.data / "inputs" / f"{a.target}.yaml"
    rafe_sd = _sub(model.sd, "diffusion_module.atom_attn_enc.ref_atom_feature_embedder")
    if getattr(model, "input_atom_transformer", None) is None:
        model.input_atom_transformer = input_atom_transformer(model.ckc, model.sd)

    rec = {"target": a.target, "fast": a.fast, "bucket": a.bucket,
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "host": os.uname().nodename,
           "stages": {}}
    arms = {}
    for name, bucket in (("plain", None), ("bucketed", a.bucket)):
        host = openfold3_host_inputs(path, cfg, model_name="openfold3",
                                     levers=tuple(getattr(model, "_levers", ())),
                                     block_bucket=bucket)
        cl, plm = ref_atom_embed(rafe_sd, host.features, host.aux["nb"])
        ai = run_input_atom_encoder(model.device, model.ckc, model.sd, host.features,
                                    host.aux, model.input_atom_transformer)
        arms[name] = {"nb": int(host.aux["nb"]), "NP": int(host.aux["NP"]),
                      "n_atom": int(host.aux["n_atom"]), "cl": cl, "plm": plm, "ai": ai}
        print(f"[stage] {name} nb={arms[name]['nb']} NP={arms[name]['NP']} "
              f"plm={tuple(plm.shape)} ai={tuple(ai.shape)}", flush=True)
    if a.poison:
        import math

        import tt_bio.openfold3_host_prep as HP
        clean_embed = HP.ref_atom_embed

        def poisoned(w, features, nb=None):
            cl, plm = clean_embed(w, features, nb)
            nbr = math.ceil(int(cl.shape[0]) / 32)
            if plm.shape[0] > nbr:
                torch.manual_seed(7)
                plm = plm.clone()
                plm[nbr:] = torch.randn_like(plm[nbr:]) * 100.0
            return cl, plm

        HP.ref_atom_embed = poisoned
        try:
            host = openfold3_host_inputs(path, cfg, model_name="openfold3",
                                         levers=tuple(getattr(model, "_levers", ())),
                                         block_bucket=a.bucket)
            arms["poisoned"] = {"ai": run_input_atom_encoder(
                model.device, model.ckc, model.sd, host.features, host.aux,
                model.input_atom_transformer)}
        finally:
            HP.ref_atom_embed = clean_embed
        print("[stage] poisoned arm done", flush=True)

    p, b = arms["plain"], arms["bucketed"]
    nb_real = p["nb"]

    def gap(x, y):
        x, y = x.float(), y.float()
        return {"max_abs": float((x - y).abs().max()), "mean_abs": float((x - y).abs().mean()),
                "equal": bool(torch.equal(x, y))}

    rec["stages"]["cl"] = gap(p["cl"], b["cl"])
    rec["stages"]["plm_real_blocks"] = gap(p["plm"], b["plm"][:nb_real])
    rec["stages"]["plm_pad_blocks_maxabs"] = float(b["plm"][nb_real:].abs().max()) \
        if b["plm"].shape[0] > nb_real else None
    rec["stages"]["ai"] = gap(p["ai"], b["ai"])
    if "poisoned" in arms:
        rec["stages"]["ai_pad_poisoned_vs_clean"] = gap(b["ai"], arms["poisoned"]["ai"])
        rec["pad_reaches_the_answer"] = not rec["stages"]["ai_pad_poisoned_vs_clean"]["equal"]
        rec["verdict"] = ("LEAK: the appended blocks change ai"
                          if rec["pad_reaches_the_answer"] else
                          "NO LEAK: the appended blocks cannot change ai; the "
                          "plain-vs-bucketed gap is reduction order")
    rec["first_moving_stage"] = next(
        (k for k in ("cl", "plm_real_blocks", "ai")
         if isinstance(rec["stages"][k], dict) and not rec["stages"][k]["equal"]), None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
