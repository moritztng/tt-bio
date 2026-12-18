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
    os.environ["TT_BIO_LEVERS"] = levers
    from tt_bio.rfd4 import engine as E

    eng = E.Engine(weights, heads_on_card=heads_on_card)
    feats = eng.featurize(spec_path)

    # Warmup (compile)
    t_c0 = time.perf_counter()
    eng.design(feats, num_designs=batch, nsteps=eng.spec.nsteps, seed=1000, rng="per_design")
    ttnn.synchronize_device(eng.device)
    compile_s = time.perf_counter() - t_c0

    # Wrap network stages and AE decoder for the warm timed batch
    net = eng.network
    acc = {"prepare_s": 0.0, "launch_s": 0.0, "collect_s": 0.0, "complete_s": 0.0, "ae_decode_s": 0.0,
           "card_heads_s": 0.0, "n_steps": 0}
    orig_prep = net.prepare
    orig_launch = net.launch
    orig_collect = net.collect
    orig_complete = net.complete
    orig_ch = net._card_heads
    orig_dec = getattr(eng, "decode", None)

    def w_prep(*a, **kw):
        t0 = time.perf_counter()
        r = orig_prep(*a, **kw)
        acc["prepare_s"] += time.perf_counter() - t0
        acc["n_steps"] += 1
        return r

    def w_launch(*a, **kw):
        t0 = time.perf_counter()
        r = orig_launch(*a, **kw)
        acc["launch_s"] += time.perf_counter() - t0
        return r

    def w_collect(*a, **kw):
        t0 = time.perf_counter()
        r = orig_collect(*a, **kw)
        acc["collect_s"] += time.perf_counter() - t0
        return r

    def w_complete(*a, **kw):
        t0 = time.perf_counter()
        r = orig_complete(*a, **kw)
        acc["complete_s"] += time.perf_counter() - t0
        return r

    def w_ch(*a, **kw):
        t0 = time.perf_counter()
        r = orig_ch(*a, **kw)
        acc["card_heads_s"] += time.perf_counter() - t0
        return r

    net.prepare = w_prep
    net.launch = w_launch
    net.collect = w_collect
    net.complete = w_complete
    net._card_heads = w_ch
    if orig_dec is not None:
        def w_dec(*a, **kw):
            t0 = time.perf_counter()
            r = orig_dec(*a, **kw)
            acc["ae_decode_s"] += time.perf_counter() - t0
            return r
        eng.decode = w_dec

    with clocksample.during(period=0.25) as clk:
        ttnn.synchronize_device(eng.device)
        t0 = time.perf_counter()
        eng.design(feats, num_designs=batch, nsteps=eng.spec.nsteps, seed=1010, rng="per_design")
        ttnn.synchronize_device(eng.device)
        total_s = time.perf_counter() - t0

    accounted = acc["prepare_s"] + acc["launch_s"] + acc["collect_s"] + acc["complete_s"] + acc["ae_decode_s"]
    rec = {
        "spec": Path(spec_path).name,
        "batch": batch,
        "levers": levers,
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "compile_s": round(compile_s, 3),
        "total_design_s": round(total_s, 3),
        "dps": round(batch / total_s, 5),
        "prepare_s": round(acc["prepare_s"], 3),
        "launch_s": round(acc["launch_s"], 3),
        "collect_s": round(acc["collect_s"], 3),
        "card_heads_s": round(acc["card_heads_s"], 3),
        "complete_s": round(acc["complete_s"], 3),
        "ae_decode_s": round(acc["ae_decode_s"], 3),
        "sampler_other_s": round(total_s - accounted, 3),
        "n_steps": acc["n_steps"],
        "aiclk": clk.summary(),
        "load": round(os.getloadavg()[0], 2),
    }
    print(json.dumps(rec, indent=2), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
