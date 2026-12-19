#!/usr/bin/env python3
"""Where the OpenFold3 sampler's per-step time goes, piece by piece (bxf-of3).

`fold_timeline.py` prices the sampler as one stage (2.286 s fast / 2.473 s normal a 512-token
page fold on `.33`, 200 steps = 11.43 / 12.36 ms a step). `bxf-ditfuse`'s census priced ONE piece
of that step, the 24-block token DiT stack, at 6.44 / 7.63 ms traced. This splits the rest.

Method: run the rollout EAGERLY (`OF3_DIFFUSION_TRACE=0`, no capture to nest inside) and bracket
each piece of `OF3DiffusionModule`'s step with `synchronize_device` on both sides. Every piece is
called exactly ONCE a step, so each carries exactly one bracket's overhead -- unlike a per-op
charge, where call counts differ by orders of magnitude and the share overstates the small ops.
The overhead itself is measured here (`null_bracket_s`, a do-nothing call bracketed the same way
once a step) and reported, so a piece's cost can be read net of it.

Eager inflates the whole step (no capture, host dispatch on the critical path), so read the
SHARES, not the absolute per-step ms; `step_eager_ms` vs the traced step says by how much.

    TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      OF3_DIFFUSION_TRACE=0 python3 perf/bxf_of3/sampler_split.py [--fast] --out out.json
"""
import argparse, gc, json, os, sys, time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]

# Every piece of the denoise step worth naming. Which of them are DISJOINT is not fixed by this
# list and must not be assumed: the single-sample route runs `_post_encoder` -> `_pre_dit`, `dit`,
# `_post_dit` -> `_decode`, while the rollout's sample-axis route (`_denoise_samples`, what a
# served fold actually takes) calls `_decode` itself and never enters `_post_dit` at all. So the
# bracket records each call's PARENT, and only the calls that ran with no other piece open are
# summed into the step. `_invariants` is reported too: the rollout caches it, so it runs once a
# fold, not once a step, and its `n` proves that.
PIECES = (("npe", "ql_at_np"), ("dm", "enc_at"), ("dm", "_pre_dit"), ("dm", "dit"),
          ("dm", "_post_dit"), ("dm", "_si_glue"), ("dm", "_decode"), ("dm", "_edm"),
          ("dm", "_invariants"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--size", type=int, default=512, help="token count: the sampler's shapes are "
                    "set by tokens and atoms, so this is the axis its pieces scale on")
    a = ap.parse_args()
    assert os.environ.get("OF3_DIFFUSION_TRACE") == "0", "run with OF3_DIFFUSION_TRACE=0"
    for p in (TREE, TREE / "scripts" / "gpu_vs_tt", TREE / "perf"):
        sys.path.insert(0, str(p))
    import clocksample
    import ttnn
    import tt_baseline as B
    import tt_bio.openfold3_fold as F
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_sampling_steps
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fx = TREE / "perf" / "size512" / "fixtures"
    one_fold = B.build_fold("openfold3", TREE / f".msa_xmodel_openfold3_{a.size}",
                            fx / f"{a.target}_{a.size}.yaml", fx / f"{a.target}_{a.size}.a3m",
                            samples=1, fast=a.fast)[0]
    one_fold()                                        # cold: compiles, and warms the eager path
    models = [o for o in gc.get_objects() if isinstance(o, F.OpenFold3)]
    assert len(models) == 1, f"expected one OpenFold3, got {len(models)}"
    m = models[0]
    dev, dm = m.device, m.sampler.dm
    owners = {"dm": dm, "npe": dm.npe}

    rec, open_stack = {}, []

    def bracket(name, fn):
        def w(*args, **kw):
            parent = open_stack[-1] if open_stack else None
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            open_stack.append(name)
            try:
                r = fn(*args, **kw)
            finally:
                open_stack.pop()
            th = time.perf_counter() - t0
            ttnn.synchronize_device(dev)
            ts = time.perf_counter() - t0
            row = rec.setdefault(name, {"n": 0, "host_s": 0.0, "synced_s": 0.0, "parents": {}})
            row["n"] += 1; row["host_s"] += th; row["synced_s"] += ts
            row["parents"][parent] = row["parents"].get(parent, 0) + 1
            if parent is None:
                row["top_s"] = row.get("top_s", 0.0) + ts
            return r
        return w

    # The overhead a bracket adds, measured in the same loop on the same device: a call that
    # does nothing, bracketed exactly like a piece, once a step.
    null = bracket("null", lambda: None)
    real_step = dm.__call__.__func__

    def step(self, *args, **kw):
        null()
        return real_step(self, *args, **kw)

    saved = {k: getattr(owners[o], k) for o, k in PIECES if hasattr(owners[o], k)}
    for o, k in PIECES:
        if hasattr(owners[o], k):
            setattr(owners[o], k, bracket(k, getattr(owners[o], k)))
    type(dm).__call__ = step
    sampler_s = None
    try:
        with clocksample.during(period=0.25) as clk:
            t0 = time.perf_counter()
            one_fold()
            wall = time.perf_counter() - t0
    finally:
        for o, k in PIECES:
            if k in saved:
                setattr(owners[o], k, saved[k])
        type(dm).__call__ = real_step
    steps = rec.get("ql_at_np", {}).get("n") or rec.get("null", {}).get("n") or 1
    cs = clk.summary().get(0) or {}
    # The step is the pieces that ran with nothing else open, minus the once-a-fold invariants
    # and the overhead probe. A piece that always ran inside another contributes nothing here.
    top_names = {k for k, v in rec.items()
                 if v.get("top_s") and k not in ("null", "_invariants")}
    piece_sum = sum(rec[k]["top_s"] for k in top_names)
    res = {"fast": a.fast, "target": a.target, "size": a.size, "steps": steps, "wall_s": round(wall, 4),
           "levers": os.environ.get("TT_BIO_LEVERS", ""),
           "null_bracket_s": round(rec.get("null", {}).get("synced_s", 0.0), 4),
           "pieces": {k: {"n": v["n"], "host_s": round(v["host_s"], 4),
                          "synced_s": round(v["synced_s"], 4),
                          "top_level_s": round(v.get("top_s", 0.0), 4),
                          "parents": {str(p): c for p, c in v.get("parents", {}).items()},
                          "ms_per_step": round(v["synced_s"] / steps * 1e3, 4),
                          "share_of_step": (round(v["top_s"] / piece_sum, 4)
                                            if k in top_names else None)}
                      for k, v in sorted(rec.items())},
           "piece_sum_s": round(piece_sum, 4),
           "step_eager_ms": round(piece_sum / steps * 1e3, 4),
           "aiclk_median": cs.get("median"), "aiclk_min": cs.get("min"),
           "loadavg": os.getloadavg()[0]}
    print(json.dumps(res), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
