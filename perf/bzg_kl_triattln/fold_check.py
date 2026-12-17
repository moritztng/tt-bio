#!/usr/bin/env python3
"""Quick full-fold compatibility check for triatt_ln knobs (especially L1_NO_HP=False with triatt_sdpa_tail).
Runs B=8 cfcb_512 baseline vs candidate, checks triatt_sdpa_tail STATS/REJECTS, coords+z digest, and wall s/fold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def _digest(arr) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--cand", default="L1_NO_HP=False,W_MCAST=1,CMP_BATCH=4,BBLK=4,BG_CPU=1,R_PACE=1")
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_ln as TL
    import tt_bio.triatt_sdpa_tail as TST
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-kl-triattln-chk-"))
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-kl-triattln", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    b0 = to_batch(state.prepare(FIXTURE, method=None, progress=state.pfn)[0], state.torch_device)
    batches = [b0] * a.b
    dev = T.get_device()

    def parse_kv(spec: str) -> dict:
        d = {}
        for item in spec.split(","):
            if not item.strip():
                continue
            k, v = item.split("=", 1)
            k, v = k.strip(), v.strip()
            d[k] = False if v == "False" else True if v == "True" else (int(v) if v.lstrip("-").isdigit() else v)
        return d

    def run_arm(name: str, overrides: dict):
        saved = {k: getattr(TL, k) for k in overrides}
        for k, v in overrides.items():
            setattr(TL, k, v)
        TL._CACHE.clear()
        TST._CACHE.clear()
        TL.STATS[:] = [0] * len(TL.STATS)
        TL.REJECTS.clear()
        TST.STATS[:] = [0] * len(TST.STATS)
        try:
            # warmup 1 fold
            torch.manual_seed(0)
            with state._maybe_ref_bf16():
                model.predict_many([b0])
            ttnn.synchronize_device(dev)
            TL.STATS[:] = [0] * len(TL.STATS)
            TST.STATS[:] = [0] * len(TST.STATS)
            # timed B folds
            with during(period=0.5) as clk:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                torch.manual_seed(0)
                with state._maybe_ref_bf16():
                    res = model.predict_many(batches)
                ttnn.synchronize_device(dev)
                dt = time.perf_counter() - t0
            r0 = res[0]
            coords = r0.get("coords") if isinstance(r0, dict) else getattr(r0, "coords", None)
            if coords is None:
                coords = r0.get("sample_atom_coords") if isinstance(r0, dict) else getattr(r0, "sample_atom_coords", None)
            if hasattr(coords, "cpu"):
                coords = coords.float().cpu().numpy()
            return dict(
                name=name, overrides=overrides, b=a.b, total_s=round(dt, 4), s_per_fold=round(dt / a.b, 4),
                clock=clk.line(), tl_stats=list(TL.STATS), tl_rejects=dict(TL.REJECTS),
                tst_stats=list(TST.STATS),
                coords_sha=_digest(coords) if coords is not None else None,
            )
        finally:
            for k, v in saved.items():
                setattr(TL, k, v)
            TL._CACHE.clear()
            TST._CACHE.clear()

    cand_over = parse_kv(a.cand)
    out = {
        "base": run_arm("base", {}),
        "l1_hp_only": run_arm("l1_hp_only", {"L1_NO_HP": False}),
        "cand_hp": run_arm("cand_hp", cand_over),
        "cand_sp2_nohp": run_arm("cand_sp2_nohp", {**cand_over, "L1_NO_HP": True, "SPLIT": 2}),
        "cand_sp2_hp": run_arm("cand_sp2_hp", {**cand_over, "L1_NO_HP": False, "SPLIT": 2}),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
