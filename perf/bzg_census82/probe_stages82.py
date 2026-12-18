#!/usr/bin/env python3
"""Fine-grained stage & residual breakdown of width-16 predict_many at 160 W."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "other512"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)

    import ttnn
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps, to_batch
    from tt_bio.runtime import seed_everything

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / "cfcb_512.yaml", fixdir / "cfcb_512.a3m"
    work = Path(a.out).parent / f"_work_stages_c{chip}"
    work.mkdir(parents=True, exist_ok=True)
    _one, meta, state = B.build_fold("boltz2", work / "msa", tgt, a3m)[:3]
    cfg = meta["job_cfg"]
    feats, _ = state.prepare(tgt, method=cfg.get("method"), progress=state.pfn)
    batch = to_batch(feats, state.torch_device)
    batches = [batch] * 16

    # Warmup
    seed_everything(cfg["seed"])
    with torch.no_grad(), state._maybe_ref_bf16():
        _ = state.model.predict_many(batches)

    # Wrap every major sub-module / helper on state.model
    dev = T.get_device()
    acc = defaultdict(float)
    cnt = defaultdict(int)

    def wrap_attr(obj, attr, label):
        orig = getattr(obj, attr)
        def wrapped(*args, **kw):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = orig(*args, **kw)
            ttnn.synchronize_device(dev)
            acc[label] += time.perf_counter() - t0
            cnt[label] += 1
            return r
        setattr(obj, attr, wrapped)

    def wrap_mod(mod, label):
        orig = mod.forward
        def wrapped(*args, **kw):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = orig(*args, **kw)
            ttnn.synchronize_device(dev)
            acc[label] += time.perf_counter() - t0
            cnt[label] += 1
            return r
        mod.forward = wrapped

    m = state.model
    wrap_mod(m.input_embedder, "input_embedder")
    wrap_mod(m.msa_module, "msa_module")
    wrap_mod(m.pairformer_module, "pairformer_module")
    wrap_mod(m.distogram_module, "distogram_module")
    wrap_mod(m.diffusion_conditioning, "diffusion_conditioning")
    wrap_attr(m.structure_module, "sample_lanes", "sample_lanes")
    wrap_mod(m.confidence_module, "confidence_module")
    wrap_attr(m, "_pred_dict", "_pred_dict")
    wrap_attr(T, "stack_structures", "stack_structures")
    if hasattr(m, "_tt_zinit_module"):
        zm = m._tt_zinit_module()
        if zm is not None:
            wrap_attr(zm, "__call__", "zinit_dev")

    # Measure synced total
    seed_everything(cfg["seed"])
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    with torch.no_grad(), state._maybe_ref_bf16():
        _ = m.predict_many(batches)
    ttnn.synchronize_device(dev)
    tot = time.perf_counter() - t0

    stages = {k: dict(s_per_fold=round(v / 16, 4), total_s=round(v, 4), calls=cnt[k])
              for k, v in sorted(acc.items(), key=lambda kv: -kv[1])}
    accounted = sum(v for k, v in acc.items() if k not in ("zinit_dev",))
    out = dict(
        chip=chip,
        total_s_per_fold=round(tot / 16, 4),
        accounted_s_per_fold=round(accounted / 16, 4),
        unaccounted_s_per_fold=round((tot - accounted) / 16, 4),
        stages=stages,
    )
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
