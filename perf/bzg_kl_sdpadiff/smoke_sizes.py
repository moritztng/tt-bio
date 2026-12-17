#!/usr/bin/env python3
"""End-to-end multi-size smoke for bzg-kl-sdpadiff: fold B rows at each size under one lever set, hash and keep
the coords.

Run once with `--levers ""` (the served set) and once with `--levers +dit_bias8`, on the same chip or on two,
then `cmp_smoke.py` joins the two files: per size the digest, whether `dit_bias8` actually staged the bias in
bfp8 (`bias8` = [staged, kept bf16]), and the RMS / max coordinate deviation in Angstrom. 500 is in the default
sizes on purpose: its mask starts at a column that is not a multiple of 16, so the lever must decline it and the
two arms must come out bit-identical there.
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
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--sizes", default="256,384,500,512,768,1024")
    ap.add_argument("--levers", default="", help='TT_BIO_LEVERS for this run, e.g. "+dit_bias8"')
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    root = a.root.resolve()
    for p in (root, root / "perf", root / "perf" / "other512", root / "scripts" / "gpu_vs_tt"):
        sys.path.insert(0, str(p))
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers
    else:
        os.environ.pop("TT_BIO_LEVERS", None)

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    fixture = root / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    seq = next(l.split(":", 1)[1].strip() for l in fixture.read_text().splitlines() if l.strip().startswith("sequence:"))
    work = Path(tempfile.mkdtemp(prefix="bzg-sdpadiff-smoke-"))
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-sdpadiff-smoke", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model

    out = dict(root=str(root), git=subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                                  capture_output=True, text=True).stdout.strip(),
               machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"), batch=a.batch,
               levers=a.levers, coords=str(a.out.with_suffix(".npz")),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sizes={})
    import numpy
    coords, b8_prev = {}, [0, 0]
    long = seq * (1 + 1024 // len(seq))
    for S in (int(x) for x in a.sizes.split(",")):
        base = long[:S]
        paths = []
        for i in range(a.batch):
            k = (i * 37) % S
            p = work / f"s{S}_v{i}.yaml"
            p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                         f"      sequence: {base[k:] + base[:k]}\n      msa: empty\n")
            paths.append(p)
        batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
        torch.manual_seed(0)
        t0 = time.perf_counter()
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        dt = time.perf_counter() - t0
        h = hashlib.sha256()
        finite = True
        cs = []
        for pr in preds:
            c = pr["coords"].detach().cpu().float().contiguous()
            finite &= bool(torch.isfinite(c).all())
            h.update(c.numpy().tobytes())
            cs.append(c.numpy())
        coords[f"s{S}"] = numpy.concatenate([x.reshape(-1, 3) for x in cs], axis=0)
        numpy.savez(a.out.with_suffix(".npz"), **coords)
        b8 = list(getattr(T, "DIT_BIAS8_STATS", []))
        out["sizes"][str(S)] = dict(digest=h.hexdigest()[:16], finite=finite, wall_s=round(dt, 2),
                                    bias8=[b8[0] - b8_prev[0], b8[1] - b8_prev[1]] if b8 else None)
        b8_prev = b8 or b8_prev
        print(json.dumps({"S": S, **out["sizes"][str(S)]}), flush=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
