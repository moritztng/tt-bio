#!/usr/bin/env python3
"""Per-stage host cost of one warm Boltz-2 fold, and which stage draws from the global RNG (BZG B3).

pipe_bench.py measures the whole loop; this one says what there is to hide and why a stream fold
can differ from predict_one. Same fixture and cfg as pipe_bench. For each of --folds folds, run
serially on the main thread after seed_everything(seed), the way _fold_boltz2 does:

    prepare -> to_batch -> embed_on_host -> predict_step -> write_result

and record wall time per stage plus every global RNG draw (torch / numpy / python random) with the
first tt_bio frame that made it. A stage that draws is a stage a host thread must not run beside
another fold.

    stage_probe.py --out <json> [--msa] [--folds 3]
"""
import argparse
import json
import random
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "b2x-flag-levers"))

import ab_flag_levers as AB  # noqa: E402

STAGE = ["idle"]
DRAWS = Counter()


def _site():
    for fr in reversed(traceback.extract_stack()[:-2]):
        if "/tt_bio/" in fr.filename:
            return f"{fr.filename.split('/tt_bio/')[-1]}:{fr.lineno} {fr.name}"
    return "?"


def _hook(mod, name, kind):
    fn = getattr(mod, name, None)
    if fn is None:
        return

    def wrapped(*a, **k):
        if "generator" not in k:
            DRAWS[(STAGE[0], kind, name, _site())] += 1
        return fn(*a, **k)

    setattr(mod, name, wrapped)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--msa", action="store_true")
    ap.add_argument("--size", default="512")
    ap.add_argument("--folds", type=int, default=3)
    args = ap.parse_args()

    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    from tt_bio.main import to_batch, write_result
    from tt_bio.runtime import seed_everything
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    _E.set_progress(lambda *a, **k: None)

    work = Path(tempfile.mkdtemp(prefix="bzg-stageprobe-"))
    msa_dir = work / "msa"
    fix = AB.FIX / f"cdk2x2_{args.size}.yaml"
    if args.msa:
        AB._seed_msa(fix, (AB.FIX / f"cdk2x2_{args.size}.a3m").read_text(), msa_dir)
    msa_dir.mkdir(parents=True, exist_ok=True)
    cfg = AB.build_cfg(msa_dir, work / "out")
    cfg["single_sequence"] = not args.msa
    path = work / "fold.yaml"
    path.write_bytes(fix.read_bytes())

    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-stageprobe", cfg)
    for d in ["warm"] + [f"f{k}" for k in range(args.folds)]:
        (work / d).mkdir()
    state.fold_one(path, dict(cfg, struct_dir=str(work / "warm")))()   # compile + warm

    for name in ("randn", "rand", "randint", "randperm", "normal", "multinomial", "bernoulli",
                 "randn_like", "rand_like", "randint_like"):
        _hook(torch, name, "torch")
    for name in ("uniform_", "normal_", "random_", "bernoulli_", "exponential_"):
        _hook(torch.Tensor, name, "torch")
    for name in ("rand", "randn", "randint", "random", "choice", "permutation", "shuffle", "normal",
                 "uniform", "integers", "geometric"):
        _hook(np.random, name, "numpy")
    for name in ("random", "randint", "choice", "sample", "shuffle", "uniform", "gauss", "randrange"):
        _hook(random, name, "python")

    def snap():
        return (torch.get_rng_state().clone(), np.random.get_state()[2], random.getstate()[1][-1])

    rows = []
    for k in range(args.folds):
        c = dict(cfg, struct_dir=str(work / f"f{k}"))
        seed_everything(cfg["seed"])
        times, moved = {}, {}

        def stage(name, fn):
            STAGE[0] = name
            s0 = snap()
            t = time.perf_counter()
            r = fn()
            times[name] = round(time.perf_counter() - t, 4)
            s1 = snap()
            moved[name] = {"torch": not torch.equal(s0[0], s1[0]), "numpy": s0[1] != s1[1],
                           "python": s0[2] != s1[2]}
            STAGE[0] = "idle"
            return r

        feats, input_struct = stage("prepare", lambda: state.prepare(path, method=c.get("method"), progress=None))
        batch = stage("to_batch", lambda: to_batch(feats, state.torch_device))
        s_inputs = stage("embed_on_host", lambda: state.model.embed_on_host(batch))
        with state._maybe_ref_bf16():
            pred = stage("predict_step", lambda: state.model.predict_step(batch, s_inputs=s_inputs))
        stage("write_result", lambda: write_result(
            pred, batch, input_struct, Path(c["struct_dir"]), c["output_format"], c["write_pae"],
            c["write_pde"], c["write_embeddings"], c.get("contact_cutoff", 8.0)))
        rows.append({"fold": k, "s": times, "rng_moved": moved})
        print(json.dumps(rows[-1]), flush=True)

    draws = [{"stage": s, "rng": kind, "fn": n, "site": site, "calls": c}
             for (s, kind, n, site), c in sorted(DRAWS.items())]
    out = {"doc": __doc__, "folds": rows, "draws": draws, "msa": args.msa}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for d in draws:
        print(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
