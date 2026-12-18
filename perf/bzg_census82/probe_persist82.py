#!/usr/bin/env python3
"""Break down prime_traced + capture_trace + conditioning upload cost in sample_lanes (160 W)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "other512"))
sys.path.insert(0, str(REPO / "perf" / "bzg_census82"))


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
    work = Path(a.out).parent / f"_work_persist_c{chip}"
    work.mkdir(parents=True, exist_ok=True)
    _one, meta, state = B.build_fold("boltz2", work / "msa", tgt, a3m)[:3]
    cfg = meta["job_cfg"]
    feats, _ = state.prepare(tgt, method=cfg.get("method"), progress=state.pfn)
    batch = to_batch(feats, state.torch_device)
    batches = [batch] * 16

    # Warmup 16-fold call
    seed_everything(cfg["seed"])
    with torch.no_grad(), state._maybe_ref_bf16():
        _ = state.model.predict_many(batches)

    # Instrument _populate_diffusion_cache and _capture_diff_trace
    timings = {"populate": [], "warmup1": [], "warmup2": [], "capture": [], "reset": []}
    orig_pop = T.DiffusionModule._populate_diffusion_cache
    orig_cap = T.DiffusionModule._capture_diff_trace
    orig_rst = T.DiffusionModule.reset_static_cache

    def timed_pop(self, *args, **kw):
        had = self._cache_get("cond_ref")
        t0 = time.perf_counter()
        res = orig_pop(self, *args, **kw)
        if had is not args[1]:
            ttnn.synchronize_device(self.tt_device)
            timings["populate"].append(time.perf_counter() - t0)
        return res

    def timed_cap(self, r_padded, times, large_seq_len, B_sz, N_padded, capture=True):
        primed = getattr(self, "_diff_trace", None)
        is_primed = primed is not None and primed.get("tid") is None and (primed["B"], primed["N_padded"]) == (B_sz, N_padded)
        t0 = time.perf_counter()
        res = orig_cap(self, r_padded, times, large_seq_len, B_sz, N_padded, capture=capture)
        ttnn.synchronize_device(self.tt_device)
        dt = time.perf_counter() - t0
        if not capture:
            timings["warmup1"].append(dt)
        else:
            timings["capture"].append(dt)
        return res

    def timed_rst(self):
        t0 = time.perf_counter()
        orig_rst(self)
        timings["reset"].append(time.perf_counter() - t0)

    T.DiffusionModule._populate_diffusion_cache = timed_pop
    T.DiffusionModule._capture_diff_trace = timed_cap
    T.DiffusionModule.reset_static_cache = timed_rst

    seed_everything(cfg["seed"])
    t_f0 = time.perf_counter()
    with torch.no_grad(), state._maybe_ref_bf16():
        _ = state.model.predict_many(batches)
    t_f1 = time.perf_counter()

    # Also measure single-step eager _step() inside prime_traced
    out = dict(
        chip=chip,
        fold_s_per_fold=round((t_f1 - t_f0) / 16, 4),
        populate_s=[round(x, 4) for x in timings["populate"]],
        populate_s_per_fold=round(sum(timings["populate"]) / 16, 4),
        prime_steps_s=[round(x, 4) for x in timings["warmup1"]],
        prime_steps_s_per_fold=round(sum(timings["warmup1"]) / 16, 4),
        capture_s=[round(x, 4) for x in timings["capture"]],
        capture_s_per_fold=round(sum(timings["capture"]) / 16, 4),
        reset_s_total=round(sum(timings["reset"]), 4),
        total_prime_cap_s_per_fold=round((sum(timings["populate"]) + sum(timings["warmup1"]) + sum(timings["capture"])) / 16, 4),
    )
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
