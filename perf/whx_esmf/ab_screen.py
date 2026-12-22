#!/usr/bin/env python3
"""Fast single-chip WH A/B screen for ESMFold2 / ESMFold2-Fast on 9TH6_512 (or any yaml).

Runs 1 cold + --reps warm folds under a given TT_BIO_LEVERS delta and prints JSON summary.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("esmfold2", "esmfold2-fast"), required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--input", required=True)
    ap.add_argument("--levers", default="", help="e.g. +ef2_atom_a2t_relu+ef2_step_rm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--tag", default="arm")
    ap.add_argument("--knobs", default="", help="comma-separated mod.attr=val overrides, e.g. trimul_tail.T2_STAGE_DBL=True")
    args = ap.parse_args()

    if args.levers:
        os.environ["TT_BIO_LEVERS"] = args.levers

    import ast
    import importlib
    import torch
    import ttnn
    from tt_bio import esmfold2_runtime as ER, weights as W
    from tt_bio.main import _read_bio_chains

    if args.knobs:
        import contextlib
        overrides = []
        for item in args.knobs.split(","):
            item = item.strip()
            if not item:
                continue
            lhs, rhs = item.split("=", 1)
            mod_name, attr = lhs.rsplit(".", 1)
            val = ast.literal_eval(rhs)
            overrides.append((mod_name, attr, val))
            print(f"KNOB {mod_name}.{attr}={rhs}", flush=True)
        _orig_wh_fast = ER._wh_fast_knob_scope
        _orig_wh_norm = ER._wh_normal_knob_scope
        @contextlib.contextmanager
        def _patched_wh_fast():
            with _orig_wh_fast():
                with ER._apply_knob_scope(tuple(overrides)):
                    yield
        @contextlib.contextmanager
        def _patched_wh_norm():
            with _orig_wh_norm():
                with ER._apply_knob_scope(tuple(overrides)):
                    yield
        ER._wh_fast_knob_scope = _patched_wh_fast
        ER._wh_normal_knob_scope = _patched_wh_norm

    repo = W.ESMFOLD2_FAST_REPO if args.model == "esmfold2-fast" else "biohub/ESMFold2"
    raw = _read_bio_chains(Path(args.input).expanduser())
    chains = raw[0] if isinstance(raw, tuple) else raw
    chains = [(c[0], c[1], None) + tuple(c[3:]) for c in chains]

    env_tt = {k: v for k, v in sorted(os.environ.items()) if k.startswith("TT_BIO_") and "LEASE" not in k}
    print(f"SCREEN tag={args.tag} model={args.model} fast={args.fast} levers={args.levers or 'default'}", flush=True)
    print(f"ENV: {json.dumps(env_tt)}", flush=True)

    model = ER.load_ttnn_esmfold2(esmfold2_repo=repo, fast=args.fast, persistent_lm=True)
    model._esmc.preload()
    dev = model.structure_head.m.tt_device

    t_w0 = time.perf_counter()
    ER.fold_complex(model, chains, num_loops=args.loops, num_sampling_steps=args.steps,
                    num_diffusion_samples=args.samples, seed=args.seed)
    ttnn.synchronize_device(dev)
    cold_s = time.perf_counter() - t_w0
    print(f"COLD_S={cold_s:.3f}", flush=True)

    reps = []
    for r in range(args.reps):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        res = ER.fold_complex(model, chains, num_loops=args.loops, num_sampling_steps=args.steps,
                              num_diffusion_samples=args.samples, seed=args.seed)
        ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t0
        pl = float(res.plddt.mean()) if hasattr(res, "plddt") else float("nan")
        ptm = float(res.ptm) if hasattr(res, "ptm") and res.ptm is not None else float("nan")
        fin = bool(torch.isfinite(res.atom_positions).all().item()) if hasattr(res, "atom_positions") else True
        reps.append({"rep": r, "s": round(dt, 4), "plddt": round(pl, 4), "ptm": round(ptm, 4), "finite": fin})
        print(f"WARM r{r}: {dt:.4f}s plddt={pl:.4f} ptm={ptm:.4f} finite={fin}", flush=True)

    ss = sorted(x["s"] for x in reps)
    med = ss[len(ss) // 2]
    out = {
        "tag": args.tag,
        "model": args.model,
        "fast": args.fast,
        "input": str(args.input),
        "levers_arg": args.levers,
        "full_levers": ER.fold_levers(args.fast),
        "env_tt_bio": env_tt,
        "cold_s": round(cold_s, 3),
        "warm_reps": reps,
        "warm_med_s": med,
        "warm_min_s": ss[0],
        "all_finite": all(x["finite"] for x in reps),
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"RESULT tag={args.tag} med={med:.4f}s min={ss[0]:.4f}s finite={out['all_finite']} saved={p}", flush=True)


if __name__ == "__main__":
    main()
