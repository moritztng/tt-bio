#!/usr/bin/env python3
"""One leg of a cross-tree B=8 cfcb_512 ABBA: time the tree given by --root, exactly as stack_ab.py times one arm.

Used when the stack under test cannot be toggled inside one process (five merged levers with their own guards):
each leg is a fresh process in the OFF or ON tree. Cold + warm run outside the lock, then --runs timed B=8 batches
behind /tmp/bzg-timing.lock with AICLK sampled during the folds. Writes walls, clock, and the coords of the last
timed batch (for the cross-tree deviation check).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--out", required=True)
a = ap.parse_args()
ROOT = Path(a.root).resolve()
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def main() -> int:
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import tt_bio
    assert Path(tt_bio.__file__).resolve().is_relative_to(ROOT), tt_bio.__file__
    from clocksample import during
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

    fixture = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    work = Path(tempfile.mkdtemp(prefix="bzg-tree-time-"))
    seq = next(l.split(":", 1)[1].strip() for l in fixture.read_text().splitlines() if l.strip().startswith("sequence:"))
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-tree-time", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        return [p["coords"].float().clone() for p in preds]

    run()
    run()
    walls = []
    with open("/tmp/bzg-timing.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        load0 = os.getloadavg()[0]
        with during(period=0.5) as clk:
            for _ in range(a.runs):
                t0 = time.perf_counter()
                coords = run()
                walls.append(round((time.perf_counter() - t0) / a.batch, 4))
        load1 = os.getloadavg()[0]
    torch.save(coords, Path(a.out).with_suffix(".pt"))
    Path(a.out).write_text(json.dumps(dict(
        root=str(ROOT), visible=os.environ.get("TT_VISIBLE_DEVICES"), B=a.batch, walls=walls,
        s_fold=round(sum(walls) / len(walls), 4), clock=clk.summary(), clock_line=clk.line(),
        load=[round(load0, 2), round(load1, 2)], at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    ), indent=1) + "\n")
    print(Path(a.out).read_text(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
