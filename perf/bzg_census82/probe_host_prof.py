#!/usr/bin/env python3
"""Profile CPU hotspots in state.prepare (featurisation) and write_result (CIF) on .33."""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import shutil
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "other512"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)

    import tt_baseline as B
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps, to_batch, write_result
    from tt_bio.runtime import seed_everything

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / "cfcb_512.yaml", fixdir / "cfcb_512.a3m"
    work = Path(a.out).parent / f"_work_hostprof_c{chip}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    _one, meta, state = B.build_fold("boltz2", work / "msa", tgt, a3m)[:3]
    cfg = meta["job_cfg"]

    paths = []
    for i in range(a.n):
        p = work / f"t_{i}.yaml"
        shutil.copy(tgt, p)
        paths.append(p)

    # Warmup 1 prepare + 1 fold
    f0, st0 = state.prepare(paths[0], method=cfg.get("method"), progress=state.pfn)
    b0 = to_batch(f0, state.torch_device)
    seed_everything(cfg["seed"])
    with torch.no_grad(), state._maybe_ref_bf16():
        preds = state.model.predict_many([b0] * 2)

    # Profile prepare x N
    pr_prep = cProfile.Profile()
    t0, c0 = time.perf_counter(), time.thread_time()
    pr_prep.enable()
    prepped = []
    for p in paths:
        f, st = state.prepare(p, method=cfg.get("method"), progress=state.pfn)
        prepped.append((f, st, to_batch(f, state.torch_device)))
    pr_prep.disable()
    prep_wall = time.perf_counter() - t0
    prep_cpu = time.thread_time() - c0

    s_prep = io.StringIO()
    pstats.Stats(pr_prep, stream=s_prep).sort_stats("cumulative").print_stats(30)

    # Profile write_result x N
    sdir = work / "cif_out"
    sdir.mkdir(parents=True, exist_ok=True)
    pr_wr = cProfile.Profile()
    t0, c0 = time.perf_counter(), time.thread_time()
    pr_wr.enable()
    for i, (_f, st, b) in enumerate(prepped):
        write_result(
            preds[i % len(preds)], b, st, sdir, cfg["output_format"],
            cfg["write_pae"], cfg["write_pde"], cfg["write_embeddings"],
            cfg.get("contact_cutoff", 8.0),
        )
    pr_wr.disable()
    wr_wall = time.perf_counter() - t0
    wr_cpu = time.thread_time() - c0

    s_wr = io.StringIO()
    pstats.Stats(pr_wr, stream=s_wr).sort_stats("cumulative").print_stats(30)

    out = dict(
        n=a.n,
        prep_wall_s=round(prep_wall, 4), prep_cpu_s=round(prep_cpu, 4),
        prep_cpu_per_fold=round(prep_cpu / a.n, 4),
        write_wall_s=round(wr_wall, 4), write_cpu_s=round(wr_cpu, 4),
        write_cpu_per_fold=round(wr_cpu / a.n, 4),
        prep_top=s_prep.getvalue(),
        write_top=s_wr.getvalue(),
    )
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"PREP: wall={prep_wall:.3f}s cpu={prep_cpu:.3f}s ({prep_cpu/a.n:.4f} s/f)")
    print(f"WRITE: wall={wr_wall:.3f}s cpu={wr_cpu:.3f}s ({wr_cpu/a.n:.4f} s/f)")
    print("--- PREP TOP ---\n" + s_prep.getvalue()[:2000])
    print("--- WRITE TOP ---\n" + s_wr.getvalue()[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
