#!/usr/bin/env python3
"""Per-module device time of one Boltz-2 trunk PairformerLayer at the page cell's shapes.

Grabs a settled trunk `PairformerLayer` call out of a real cdk2x2 fold (aborted at the grab, as
`perf/b2z_kernel_census/kernel_census.py` does), then replays it `--reps` times with a marker
around each sub-module call, so every device program can be attributed to the module that issued it:

  trimul_out, trimul_in, triatt_start, triatt_end, transition_z, apb, transition_s, other

Two instruments, one per process, never mixed in one table:

  --mode wall     synced wall per module (ttnn.synchronize_device before and after each module).
                  Runs on the shipped ttnn wheel.
  --mode profile  device profiler. Each module is bracketed by a run of K one-core `ttnn.exp`
                  programs on a 32x32 tile, K = 4 + 2*module_id (start) or 5 + 2*module_id (end),
                  because the 0.68 ops report carries no input shapes. Run under
                  `python -m tracy -r --no-op-info-cache --op-support-count N -- roof_census.py ...`
                  against the Tracy build; `roof_report.py` splits the CSV.

AICLK is sampled during the timed region (perf/clocksample.py), card 0 by default.
`--add-levers a,b` adds levers to the model's own set (as xmodel_ab.py's --ab-lever does).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
sys.path.insert(0, str(ROOT / "scripts" / "gpu_vs_tt"))

MODULES = ("trimul_out", "trimul_in", "triatt_start", "triatt_end", "transition_z", "apb",
           "transition_s")
FENCE_N = 3


class Grabbed(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", required=True, choices=("wall", "profile"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--add-levers", default="")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    OUT: dict = {}

    def dump():
        a.out.write_text(json.dumps(OUT, indent=1))

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_baseline as B
    import clocksample
    from tt_bio.main import _resolve_recycling_steps

    OUT["env"] = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": a.mode,
                  "card": os.environ.get("TT_VISIBLE_DEVICES"), "reps": a.reps, "size": a.size,
                  "commit": os.popen(f"git -C {ROOT} rev-parse --short HEAD").read().strip(),
                  "ttnn": ttnn.__file__, "add_levers": a.add_levers,
                  "loadavg": open("/proc/loadavg").read().split()[:3]}
    dump()

    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    B.SAMPLING_STEPS = 200
    snap = list(sys.path)
    sys.path.insert(0, str(ROOT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg()
    fix = ROOT / "perf" / "size512" / "fixtures"
    msa = ROOT / "perf" / "b2z_kernel_census" / f".msa_{a.size}"
    one_fold, meta, state = B.build_fold("boltz2", msa, fix / f"cdk2x2_{a.size}.yaml",
                                         fix / f"cdk2x2_{a.size}.a3m")
    dev = T.get_device()
    holders = [o for o in [state.model, *vars(state.model).values()]
               if isinstance(getattr(o, "_levers", None), frozenset)]
    add = frozenset(x for x in a.add_levers.split(",") if x)
    for o in holders:
        o._levers = o._levers | add
    OUT["env"]["levers"] = sorted(holders[0]._levers) if holders else None
    dump()

    # --- grab a settled trunk layer (transform_s set: the trunk/confidence stack, not MSA) ---
    cls = T.PairformerLayer
    orig = cls.__dict__["__call__"]
    grabs, counts = {}, [0]

    def clone(x):
        return ttnn.clone(x) if isinstance(x, ttnn.Tensor) else x

    def grab(self_obj, *args, **kw):
        counts[0] += 1
        out = orig(self_obj, *args, **kw)
        if counts[0] >= 3 and getattr(self_obj, "transform_s", False):
            grabs["g"] = (self_obj, tuple(clone(x) for x in args), {k: clone(v) for k, v in kw.items()})
            raise Grabbed
        return out
    cls.__call__ = grab
    t0 = time.perf_counter()
    try:
        one_fold()
    except Grabbed:
        pass
    finally:
        cls.__call__ = orig
    OUT["precursor_s"] = round(time.perf_counter() - t0, 3)
    if "g" not in grabs:
        OUT["error"] = "no trunk PairformerLayer grabbed"
        dump()
        return 1
    layer, args, kwargs = grabs["g"]
    OUT["arg_shapes"] = [list(x.shape) if hasattr(x, "shape") else type(x).__name__ for x in args]
    OUT["kwargs"] = {k: (list(v.shape) if hasattr(v, "shape") else repr(v)[:60]) for k, v in kwargs.items()}

    # --- module markers ---
    owner = {id(layer.triangle_multiplication_start): "trimul_out",
             id(layer.triangle_multiplication_end): "trimul_in",
             id(layer.triangle_attention_start): "triatt_start",
             id(layer.triangle_attention_end): "triatt_end",
             id(layer.transition_z): "transition_z",
             id(layer.attention_pair_bias): "apb",
             id(layer.transition_s): "transition_s"}
    tile = ttnn.from_torch(torch.ones(1, 1, 32, 32), layout=ttnn.TILE_LAYOUT,
                           dtype=ttnn.bfloat16, device=dev)

    def burst(k):
        for _ in range(k):
            ttnn.exp(tile)

    wall: dict = {}
    depth = [0]

    def wrap(mcls):
        o = mcls.__dict__["__call__"]

        def w(self_obj, *ar, **kw):
            name = owner.get(id(self_obj))
            if name is None or depth[0]:
                return o(self_obj, *ar, **kw)
            mid = MODULES.index(name)
            depth[0] += 1
            try:
                if a.mode == "profile":
                    burst(4 + 2 * mid)
                    r = o(self_obj, *ar, **kw)
                    burst(5 + 2 * mid)
                else:
                    ttnn.synchronize_device(dev)
                    s = time.perf_counter()
                    r = o(self_obj, *ar, **kw)
                    ttnn.synchronize_device(dev)
                    wall.setdefault(name, []).append(time.perf_counter() - s)
            finally:
                depth[0] -= 1
            return r
        mcls.__call__ = w
        return lambda: setattr(mcls, "__call__", o)

    restores = [wrap(c) for c in {type(layer.triangle_multiplication_start),
                                  type(layer.triangle_attention_start),
                                  type(layer.transition_z), type(layer.transition_s),
                                  type(layer.attention_pair_bias)}]
    OUT["module_types"] = {n: type(getattr(layer, f)).__name__ for n, f in (
        ("trimul", "triangle_multiplication_start"), ("triatt", "triangle_attention_start"),
        ("transition_z", "transition_z"), ("apb", "attention_pair_bias"))}

    def fence():
        for _ in range(FENCE_N):
            ttnn.exp(tile)
        ttnn.synchronize_device(dev)

    def call():
        # the layer consumes/overwrites z in place on the add_to_input path: feed a fresh clone
        ar = tuple(clone(x) for x in args)
        ttnn.synchronize_device(dev)
        return layer(*ar, **kwargs)

    scope = T.lever_scope(holders[0]._levers)   # the model's own set, as under_lever_scope gives a fold
    scope.__enter__()
    for _ in range(3):
        call()
    ttnn.synchronize_device(dev)
    wall.clear()
    fence()
    layer_s = []
    with clocksample.during(period=0.2) as clk:
        for _ in range(a.reps):
            ar = tuple(clone(x) for x in args)
            ttnn.synchronize_device(dev)
            s = time.perf_counter()
            layer(*ar, **kwargs)
            ttnn.synchronize_device(dev)
            layer_s.append(time.perf_counter() - s)
    fence()
    scope.__exit__(None, None, None)
    for r in restores:
        r()
    OUT["aiclk"] = {k: v for k, v in (clk.summary().get(0) or {}).items()}
    OUT["layer_synced_ms"] = [round(1e3 * x, 3) for x in layer_s]
    OUT["layer_synced_ms_median"] = round(1e3 * st.median(layer_s), 3)
    if wall:
        OUT["module_synced_ms_median"] = {k: round(1e3 * st.median(v), 3) for k, v in wall.items()}
        OUT["module_calls_per_rep"] = {k: len(v) / a.reps for k, v in wall.items()}
    OUT["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    dump()
    print(json.dumps({k: OUT.get(k) for k in ("layer_synced_ms_median", "module_synced_ms_median", "aiclk")}), flush=True)
    print("DONE", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
