#!/usr/bin/env python3
"""Does `OpenFold3.fold_many` compute what `fold` computes? (bxf-of3)

Captures one real target's `fold` keyword set out of the page fixture, folds it alone, then
folds the SAME target twice as a two-member batch. Two things have to hold and neither is a
timing claim:

  * member 0 and member 1 must come back IDENTICAL to each other -- they are the same target
    with the same seed, so any difference is the member axis leaking between members;
  * member 0 must match the single fold at the same seed, to within the last-bit move the
    `[1, ...]` atom shape already shows (the batched arm folds its atom legs at a member
    index, the single arm at a hardcoded leading 1). The number printed is the max absolute
    coordinate difference in Angstrom, next to the pLDDT of each arm.

Usage: TT_VISIBLE_DEVICES=<chip> ... python3 perf/bxf_of3/foldmany_smoke.py --fast --out x.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tree", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=None,
                    help="rollout steps; a SHORT rollout is the control that separates a wiring "
                         "defect from 200 steps of chaotic amplification")
    a = ap.parse_args()
    global TREE
    TREE = (a.tree or TREE).resolve()
    for p in (TREE, TREE / "scripts" / "gpu_vs_tt", TREE / "perf"):
        sys.path.insert(0, str(p))
    import torch
    import tt_baseline as B
    import tt_bio.openfold3_fold as F
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")

    cap: dict = {}
    orig = F.OpenFold3.fold

    def spy(self, **kw):
        cap.setdefault("kw", kw)
        cap.setdefault("model", self)
        return orig(self, **kw)

    F.OpenFold3.fold = spy
    fx = TREE / "perf" / "size512" / "fixtures"
    one = B.build_fold("openfold3", TREE / ".msa_xmodel_openfold3_512",
                       fx / "cdk2x2_512.yaml", fx / "cdk2x2_512.a3m",
                       samples=1, fast=a.fast)[0]
    one()                                     # cold: compiles, and captures the kwargs
    F.OpenFold3.fold = orig
    m, kw = cap["model"], dict(cap["kw"])
    roll = {k: kw.pop(k) for k in ("no_rollout_steps", "seed", "no_samples",
                                   "max_parallel_samples", "distogram") if k in kw}
    kw.pop("progress_fn", None)
    steps, seed = a.steps or roll["no_rollout_steps"], roll["seed"]

    t0 = time.perf_counter()
    single = orig(m, no_rollout_steps=steps, seed=seed, no_samples=1, **kw)
    t_single = time.perf_counter() - t0
    gc.collect()
    t0 = time.perf_counter()
    many = m.fold_many([dict(kw), dict(kw)], no_rollout_steps=steps, seed=seed)
    t_many = time.perf_counter() - t0

    def plddt(res):
        c = res.confidence[res.best_index] if res.confidence else None
        if c is None or "plddt" not in c:
            return None
        v = c["plddt"]
        return float(v.mean()) if hasattr(v, "mean") else float(v)

    x0, x1 = many[0].samples[0], many[1].samples[0]
    xs = single.samples[0]
    # The bar is written in aligned Angstrom (0.60 A kill bar at 512 aa, 1.84 A seed floor), so
    # the unaligned max coordinate difference below is reported beside it and not instead of it:
    # it counts the global rotation the rollout's own augmentation leaves in the frame.
    from tt_bio.openfold3_fold import kabsch_rmsd
    aligned = float(kabsch_rmsd(x0.double(), xs.double()))
    out = {"fast": a.fast, "steps": steps, "seed": seed,
           # No clock is sampled here and these walls are not paired: they say the batched
           # path RAN, nothing about how fast it is. The width curve is the timing instrument.
           "single_s_indicative": round(t_single, 4),
           "many_s_indicative": round(t_many, 4),
           "member_vs_member_max_A": float((x0 - x1).abs().max()),
           "member0_vs_single_max_A": float((x0 - xs).abs().max()),
           "member0_vs_single_aligned_rmsd_A": round(aligned, 4),
           "plddt_single": plddt(single),
           "plddt_members": [plddt(r) for r in many]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
