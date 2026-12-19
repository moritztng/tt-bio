#!/usr/bin/env python3
"""Decompose one warm engine.design() call into prepare / launch / collect / complete / ae_decode
and test +trunk_trace at 128 b64 & 256 b16 on Blackhole.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import ttnn  # noqa: E402


def run_one_diag(spec_path: str, weights: str, batch: int, levers: str, heads_on_card: bool, out_path: Path):
    """Time one warm `DesignEngine.design()` and split it by FlowNetwork stage.

    `FlowNetwork` is rebuilt inside every `design()` call, so the stages are timed by wrapping the
    class methods for the measured call, not an instance.
    """
    os.environ["TT_BIO_LEVERS"] = levers
    from tt_bio import rfd4
    from tt_bio.rfd4 import engine as E
    from tt_bio.rfd4 import network as N

    out_path.parent.mkdir(parents=True, exist_ok=True)
    eng = E.DesignEngine(weights, recipe="thinking_medium")
    eng.heads_on_card = heads_on_card
    eng.max_parallel_samples = batch
    ex = rfd4.prepare_examples(spec_path, out_path.parent / "inputs")[0]
    feats, _atom_array = rfd4.featurize(ex.cif, seed=1000)
    dev = eng._device

    t_c0 = time.perf_counter()
    eng.design(feats, num_designs=batch, nsteps=eng.spec.nsteps, seed=1000, rng="per_design")
    ttnn.synchronize_device(dev)
    compile_s = time.perf_counter() - t_c0

    acc = {"prepare_s": 0.0, "launch_s": 0.0, "collect_s": 0.0, "complete_s": 0.0,
           "card_heads_s": 0.0, "decode_s": 0.0, "n_prepare": 0}
    stages = {"prepare": "prepare_s", "launch": "launch_s", "collect": "collect_s",
              "complete": "complete_s", "_card_heads": "card_heads_s"}
    saved = {}

    def wrap(owner, name, key, counts=False):
        orig = getattr(owner, name)
        saved[(owner, name)] = orig

        def timed(*a, **kw):
            t0 = time.perf_counter()
            try:
                return orig(*a, **kw)
            finally:
                acc[key] += time.perf_counter() - t0
                if counts:
                    acc["n_prepare"] += 1
        setattr(owner, name, timed)

    for name, key in stages.items():
        wrap(N.FlowNetwork, name, key, counts=(name == "prepare"))
    wrap(E.DesignEngine, "decode", "decode_s")
    try:
        with clocksample.during(period=0.25) as clk:
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            eng.design(feats, num_designs=batch, nsteps=eng.spec.nsteps, seed=1010, rng="per_design")
            ttnn.synchronize_device(dev)
            total_s = time.perf_counter() - t0
    finally:
        for (owner, name), orig in saved.items():
            setattr(owner, name, orig)

    # `_card_heads` runs inside `collect`, so it is a split of it, not an addition.
    accounted = acc["prepare_s"] + acc["launch_s"] + acc["collect_s"] + acc["complete_s"] + acc["decode_s"]
    rec = {
        "spec": Path(spec_path).name,
        "batch": batch,
        "levers": levers,
        "heads_on_card": heads_on_card,
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "compile_s": round(compile_s, 3),
        "total_design_s": round(total_s, 3),
        "dps": round(batch / total_s, 5),
        "prepare_s": round(acc["prepare_s"], 3),
        "launch_s": round(acc["launch_s"], 3),
        "collect_s": round(acc["collect_s"], 3),
        "card_heads_s": round(acc["card_heads_s"], 3),
        "complete_s": round(acc["complete_s"], 3),
        "decode_s": round(acc["decode_s"], 3),
        "sampler_other_s": round(total_s - accounted, 3),
        "n_prepare": acc["n_prepare"],
        "chunk_width": getattr(eng, "chunk_width", None),
        "aiclk": clk.summary(),
        "load": round(os.getloadavg()[0], 2),
    }
    print(json.dumps(rec, indent=2), flush=True)
    out_path.write_text(json.dumps(rec, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--levers", required=True)
    ap.add_argument("--heads-on-card", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_one_diag(a.spec, a.weights, a.batch, a.levers, a.heads_on_card, Path(a.out))


if __name__ == "__main__":
    main()
