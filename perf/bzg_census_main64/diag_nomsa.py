#!/usr/bin/env python3
"""Why does the B=8 cfcb_512 (single-sequence, empty MSA) ABBA arm A read pLDDT 0.34 while the
`+pair_trans_pb` arm reads 0.73? One process per arm, same chip, same fixture as `abba_b8.py`:

  * B=8 warm `predict_many`, per-fold pLDDT / pTM / coords digest (per fold, not concatenated),
  * then B=1 on fold 0 alone, to separate a batching effect from a lever effect.

Arms are TT_BIO_LEVERS specs; the caller sets the env. `+pair_trans_pb-pair_trans_pb` is the control
that sets the env to exactly the model's own graded set, so an env-presence effect shows up as a
difference against the unset arm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


def _digest(t) -> str:
    return hashlib.sha256(t.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _setup(repo: Path, batch_n: int, arm: str, overrides: dict | None = None, sites: str = "all"):
    for p in (repo, repo / "perf", repo / "perf" / "other512", repo / "scripts" / "gpu_vs_tt"):
        sys.path.insert(0, str(p))

    if overrides:
        from tt_bio import pair_trans_pb as _ptpb
        for k, v in overrides.items():
            if not hasattr(_ptpb, k):
                raise SystemExit(f"pair_trans_pb has no knob {k}")
            setattr(_ptpb, k, v)

    if sites != "all":
        # Which call site does the fused kernel break on? `Transition.pair_trans_pb` returning None is
        # exactly how the op declines, so the stock path runs for the sites this arm switches off:
        # pb is not None only in PairformerLayer (Transition(z) fused with APB._pair_bias); every
        # trans-only site (MSA, Confidence, PairConditioning) passes pb=None.
        import tt_bio.tenstorrent as _T
        _orig = _T.Transition.pair_trans_pb

        def _gated(self, x, pb=None, **kw):
            if (pb is None) != (sites == "trans"):
                return None
            return _orig(self, x, pb=pb, **kw)

        _T.Transition.pair_trans_pb = _gated

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    from tt_bio.runtime import seed_everything
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    fixture = repo / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    seq = next(
        line.split(":", 1)[1].strip()
        for line in fixture.read_text().splitlines()
        if line.strip().startswith("sequence:")
    )
    work = Path(tempfile.mkdtemp(prefix=f"bzg-diag-{arm}-"))
    paths = []
    for i in range(batch_n):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n"
        )
        paths.append(p)

    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run(f"bzg-diag-{arm}", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run(idxs):
        seed_everything(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many([batches[i] for i in idxs])
        ttnn.synchronize_device(T.get_device())
        return preds

    return run


def _rows(preds, idxs):
    return [
        dict(fold=i, plddt=round(float(p["plddt"].mean().item()), 6),
             ptm=round(float(p["ptm"].item()), 6), coords=_digest(p["coords"]))
        for i, p in zip(idxs, preds)
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--arm", required=True, help="label only; the caller sets TT_BIO_LEVERS")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", default="all", choices=("all", "pairformer", "trans"),
                    help="which pair_trans_pb call sites stay fused; the rest take the stock path")
    ap.add_argument("--set", dest="knobs", default="",
                    help="comma-separated tt_bio.pair_trans_pb knob overrides, e.g. LN1P=0,FAST_RSQRT=0")
    args = ap.parse_args()

    overrides = {}
    for item in filter(None, (x.strip() for x in args.knobs.split(","))):
        k, _, v = item.partition("=")
        overrides[k.strip()] = int(v) if v.strip().lstrip("-").isdigit() else v.strip()

    repo = Path(args.repo).resolve()
    run = _setup(repo, args.batch, args.arm, overrides, args.sites)
    big = list(range(args.batch))
    _ = run(big)                      # cold
    warm = _rows(run(big), big)       # warm B=N
    one = _rows(run([0]), [0])        # same fold, alone

    try:
        from tt_bio import pair_trans_pb
        stats = list(pair_trans_pb.STATS)
    except Exception:
        stats = None

    res = dict(
        arm=args.arm,
        levers=os.environ.get("TT_BIO_LEVERS"),
        knob_overrides=overrides,
        sites=args.sites,
        levers_set="TT_BIO_LEVERS" in os.environ,
        repo=str(repo),
        git=subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=args.batch,
        batched=warm,
        single=one,
        batched_mean_plddt=round(sum(r["plddt"] for r in warm) / len(warm), 6),
        single_matches_batched=(one[0]["coords"] == warm[0]["coords"]),
        ptpb_total=stats,
    )
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
