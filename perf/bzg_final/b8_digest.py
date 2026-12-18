#!/usr/bin/env python3
"""Bit-exactness check for B=8 real-MSA cropped-512 (exercises cond_l1 fused sigmoid + Boltz2HostProcess).

Runs width-8 predict_many on one chip for one arm using the exact served Boltz-2 config and writes
sorted CIF sha256 digests + pLDDTs + fused-kernel served/declined counters to `--out`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--target", default="9TH6_512")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--host-mode", choices=("process", "thread"), default="thread")
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    repo = a.repo.resolve()
    sys.path.insert(0, str(repo))

    if a.work_dir.exists():
        shutil.rmtree(a.work_dir)
    a.work_dir.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    tgt = a.data / "inputs" / f"{a.target}.yaml"
    msa_dir = a.data / "msa"

    # Build the exact served Boltz-2 config via CLI capture (same mechanism as perf/spd/bench.py)
    import tt_bio.main as M

    class _Stop(BaseException):
        pass

    captured = {}

    def _capture(*args, **kw):
        captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop()

    orig_run, orig_ctl = M._dispatch_run, M._dispatch_to_controller
    M._dispatch_run = _capture
    M._dispatch_to_controller = _capture
    try:
        argv = [
            "predict", str(tgt), "--model", "boltz2",
            "--diffusion_samples", "1", "--seed", str(a.seed),
            "--accelerator", "tenstorrent", "--output_format", "cif",
            "--msa_dir", str(msa_dir), "--msa_cache_only",
            "--out_dir", str(a.work_dir / "cli"),
        ]
        try:
            M.cli.main(argv, standalone_mode=False)
        except _Stop:
            pass
    finally:
        M._dispatch_run = orig_run
        M._dispatch_to_controller = orig_ctl

    cfg = dict(captured["payload"]["config"])

    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)

    import tt_bio.tenstorrent as T
    from tt_bio import worker as W
    from tt_bio.main import to_batch, write_result
    from tt_bio.runtime import seed_everything

    assert Path(T.__file__).resolve().is_relative_to(repo), f"tt_bio from {T.__file__}"
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("b8_digest", cfg)

    inp_dir = a.work_dir / "in"
    inp_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(a.width):
        p = inp_dir / f"{a.target}_{i}.yaml"
        shutil.copy(tgt, p)
        paths.append(p)

    out_dir = a.work_dir / "cifs"
    out_dir.mkdir(parents=True, exist_ok=True)

    import tt_bio.addcmul_at as AA
    import tt_bio.mm_gres as MG
    AA.STATS[:] = [0, 0]
    MG.STATS[:] = [0, 0]
    T.DIT_GRES_STATS[:] = [0, 0]

    if a.host_mode == "process":
        from tt_bio.hostproc import Boltz2HostProcess

        hp = Boltz2HostProcess(cfg, nice=10, torch_threads=1, sched_idle=False)
        try:
            b_id, slot_idx, batches, _pw, _pc = hp.unpack_prep(hp.submit_prep(paths).result())
            seed_everything(a.seed)
            with torch.no_grad(), state._maybe_ref_bf16():
                preds = state.model.predict_many(batches)
            wf = hp.submit_write(b_id, preds, out_dir, compute_digests=True)
            del preds, batches
            hp.release_slot(slot_idx)
            cifs, plddts, _m, _ww, _wc = wf.result()
        finally:
            hp.shutdown(wait=True)
    else:
        prepared = []
        for p in paths:
            feats, st = state.prepare(p, method=cfg.get("method"), progress=state.pfn)
            prepared.append((feats, st, to_batch(feats, state.torch_device)))
        seed_everything(a.seed)
        with torch.no_grad(), state._maybe_ref_bf16():
            preds = state.model.predict_many([x[2] for x in prepared])
        plddts = []
        for (_f, st, batch), pred in zip(prepared, preds):
            m, _ = write_result(
                pred, batch, st, out_dir, cfg["output_format"],
                cfg["write_pae"], cfg["write_pde"], cfg["write_embeddings"],
                cfg.get("contact_cutoff", 8.0),
            )
            plddts.append(round(float(m["plddt"]), 6))
        cifs = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in out_dir.rglob("*.cif"))

    rec = {
        "target": a.target,
        "width": a.width,
        "seed": a.seed,
        "host_mode": a.host_mode,
        "chip": os.environ.get("TT_VISIBLE_DEVICES"),
        "cifs": cifs,
        "plddts": plddts,
        "addcmul_at_stats": list(AA.STATS),
        "mm_gres_stats": list(MG.STATS),
        "dit_gres_stats": list(T.DIT_GRES_STATS),
    }
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"[b8_digest] {a.target} w={a.width} mode={a.host_mode} dg0={cifs[0]} "
          f"addcmul_at={rec['addcmul_at_stats']} mm_gres={rec['mm_gres_stats']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
