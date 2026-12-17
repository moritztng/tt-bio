#!/usr/bin/env python3
"""Per-program device time of ONE Boltz-2 diffusion step at the page cell (BZX row D3, lever L2).

RECENSUS.md puts the traced step at ~10.8 ms device against a ~1.2-1.5 ms byte floor and 371
programs. Nobody has seen WHICH programs. This grabs a settled diffusion step out of a real
cdk2x2_512 fold and replays it `--reps` times with a marker burst around each region, so every
device program is attributed to the region that issued it:

  dit_enc (atom DiT encoder), dit_token (token DiT), dit_dec (atom DiT decoder),
  cond (per-step conditioning), s_to_a, other (step glue: r_to_q, a2t/t2a, norms, feat_to_pos)

Two instruments, one per process, never mixed in one table (roof_census.py's split):

  --mode wall     synced wall per region (ttnn.synchronize_device around each). Shipped wheel.
  --mode profile  device profiler. Each region is bracketed by a run of K one-core `ttnn.exp`
                  programs on a 32x32 tile, K = 4 + 2*region_id (start), 5 + 2*region_id (end),
                  fences of 3 around the timed block. Run under
                  `python -m tracy -r --no-op-info-cache --op-support-count N -- step_census.py`
                  against the Tracy build; `step_report.py` splits the CSV.

The replayed step is exactly what the trace captures: `_run_diffusion_device` over the cached
conditioning, the same call `_capture_diff_trace` records. AICLK is sampled during the timed reps.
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

REGIONS = ("dit_enc", "dit_token", "dit_dec", "cond", "s_to_a")
FENCE_N = 3


class Grabbed(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", required=True, choices=("wall", "profile"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warm-steps", type=int, default=4, help="real steps run before the timed reps")
    ap.add_argument("--recycles", type=int, default=None)
    ap.add_argument("--add-levers", default="")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    OUT: dict = {}

    def dump():
        a.out.write_text(json.dumps(OUT, indent=1))

    import torch
    torch.set_grad_enabled(False)
    if a.add_levers:
        from tt_bio.boltz2 import BH_LEVERS_NORMAL
        os.environ["TT_BIO_LEVERS"] = ",".join(sorted(BH_LEVERS_NORMAL | set(a.add_levers.split(","))))
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_baseline as B
    import clocksample
    from tt_bio.main import (_resolve_recycling_steps, _detect_p300_devices,
                             _find_ttnn_mesh_graph_descriptor)

    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    OUT["env"] = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": a.mode,
                  "card": os.environ.get("TT_VISIBLE_DEVICES"), "reps": a.reps, "size": a.size,
                  "commit": os.popen(f"git -C {ROOT} rev-parse --short HEAD").read().strip(),
                  "ttnn": ttnn.__file__, "add_levers": a.add_levers,
                  "levers_env": os.environ.get("TT_BIO_LEVERS", "(model default)"),
                  "loadavg": open("/proc/loadavg").read().split()[:3]}
    dump()

    B.SAMPLING_STEPS = 200
    B.RECYCLING_STEPS = _resolve_recycling_steps(a.recycles, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(ROOT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=False)   # untraced: the step issues its own programs

    fixdir = ROOT / "perf" / "size512" / "fixtures"
    msa_dir = ROOT / f".msa_xmodel_boltz2_{a.size}"
    one_fold, meta, state = B.build_fold("boltz2", msa_dir,
                                         fixdir / f"{a.target}_{a.size}.yaml",
                                         fixdir / f"{a.target}_{a.size}.a3m",
                                         fast=False, trace=False,
                                         recycling_steps=a.recycles)[:3]
    dev = T.get_device()
    tile = [None]

    # --- region markers, installed for the timed reps only ---
    wall: dict = {}
    depth = [0]
    owner: dict = {}

    def burst(k):
        for _ in range(k):
            ttnn.exp(tile[0])

    def marked(name, fn, *ar, **kw):
        if depth[0]:
            return fn(*ar, **kw)
        rid = REGIONS.index(name)
        depth[0] += 1
        try:
            if a.mode == "profile":
                burst(4 + 2 * rid)
                r = fn(*ar, **kw)
                burst(5 + 2 * rid)
            else:
                ttnn.synchronize_device(dev)
                s = time.perf_counter()
                r = fn(*ar, **kw)
                ttnn.synchronize_device(dev)
                wall.setdefault(name, []).append(time.perf_counter() - s)
        finally:
            depth[0] -= 1
        return r

    restores = []

    def wrap_cls(cls, meth="__call__"):
        o = cls.__dict__[meth]

        def w(self_obj, *ar, **kw):
            name = owner.get(id(self_obj))
            if name is None:
                return o(self_obj, *ar, **kw)
            return marked(name, lambda *x, **y: o(self_obj, *x, **y), *ar, **kw)
        setattr(cls, meth, w)
        restores.append(lambda: setattr(cls, meth, o))

    def wrap_method(cls, meth, name):
        o = getattr(cls, meth)

        def w(self_obj, *ar, **kw):
            if id(self_obj) not in owner:
                return o(self_obj, *ar, **kw)
            return marked(name, lambda *x, **y: o(self_obj, *x, **y), *ar, **kw)
        setattr(cls, meth, w)
        restores.append(lambda: setattr(cls, meth, o))

    # --- hook the step: run warm steps, then the timed reps, then abort the fold ---
    step_orig = T.Diffusion.__dict__["__call__"]
    calls = [0]

    def hooked(self_obj, *ar, **kw):
        calls[0] += 1
        if calls[0] < a.warm_steps:
            return step_orig(self_obj, *ar, **kw)
        # the lazy caches (_s_conditioned, _c_reshaped, per-layer s_o) are warm by now
        owner.update({id(self_obj.encoder): "dit_enc",
                      id(self_obj.token_transformer): "dit_token",
                      id(self_obj.decoder): "dit_dec",
                      id(self_obj): "cond_or_s_to_a"})
        OUT["step_arg_shapes"] = [list(x.shape) if hasattr(x, "shape") else type(x).__name__ for x in ar]
        tile[0] = ttnn.from_torch(torch.ones(1, 1, 32, 32), layout=ttnn.TILE_LAYOUT,
                                  dtype=ttnn.bfloat16, device=dev)
        wrap_cls(T.DiffusionTransformer)
        wrap_method(T.Diffusion, "_conditioning", "cond")
        wrap_method(T.Diffusion, "_s_to_a", "s_to_a")

        def fence():
            for _ in range(FENCE_N):
                ttnn.exp(tile[0])
            ttnn.synchronize_device(dev)

        for _ in range(2):                      # warm the marked path itself
            step_orig(self_obj, *ar, **kw)
        ttnn.synchronize_device(dev)
        wall.clear()
        step_s = []
        fence()
        with clocksample.during(period=0.2) as clk:
            for _ in range(a.reps):
                ttnn.synchronize_device(dev)
                s = time.perf_counter()
                out = step_orig(self_obj, *ar, **kw)
                ttnn.synchronize_device(dev)
                step_s.append(time.perf_counter() - s)
                if hasattr(out, "shape"):
                    ttnn.deallocate(out)
            # wall mode: keep the chip on this step ~1 s so the 0.2 s sampler reads the clock it ran at
            # (5 reps x 12 ms fit inside one sampler period and came back unclocked). Profile mode
            # must not add programs: step_report splits the CSV by --reps.
            t_end = time.perf_counter() + (1.0 if a.mode == "wall" else 0.0)
            while time.perf_counter() < t_end:
                out = step_orig(self_obj, *ar, **kw)
                ttnn.synchronize_device(dev)
                if hasattr(out, "shape"):
                    ttnn.deallocate(out)
        fence()
        OUT["aiclk"] = clk.summary()
        OUT["step_synced_ms"] = [round(1e3 * x, 3) for x in step_s]
        OUT["step_synced_ms_median"] = round(1e3 * st.median(step_s), 3)
        if wall:
            OUT["region_synced_ms_median"] = {k: round(1e3 * st.median(v), 3) for k, v in wall.items()}
            OUT["region_calls_per_rep"] = {k: len(v) / a.reps for k, v in wall.items()}
        raise Grabbed
    T.Diffusion.__call__ = hooked

    t0 = time.perf_counter()
    try:
        one_fold()
    except Grabbed:
        pass
    finally:
        T.Diffusion.__call__ = step_orig
        for r in restores:
            r()
    OUT["precursor_s"] = round(time.perf_counter() - t0, 3)
    OUT["recycling_steps"] = meta.get("recycling_steps")
    OUT["levers"] = sorted(getattr(state.model, "_levers", ()) or ())
    OUT["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    dump()
    print(json.dumps({k: OUT.get(k) for k in
                      ("step_synced_ms_median", "region_synced_ms_median", "aiclk")}, indent=1), flush=True)
    print("DONE", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
