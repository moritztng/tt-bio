#!/usr/bin/env python3
"""Host attribution for one warm Boltz-2 fold: cProfile, self time, host functions only.

The fold is device-bound (state/bzx/census-progress.md), so wall time inside a ttnn call is mostly
the chip. What this answers is the other question: of the ~0.9 s the host owns (featurization, the
input embedder, the per-step sampler math, the CIF write), which functions hold it. Read tottime
(self), never cumtime: a host function that waits on the chip shows the chip's time in cumtime.
cProfile costs ~1 us a call and the fold makes ~66k ttnn calls, so this is attribution, not a wall.
"""
import argparse, cProfile, io, json, os, pstats, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    import tt_bio.tenstorrent as T
    import tt_baseline as B
    from tt_bio.main import (_resolve_sampling_steps, _resolve_recycling_steps,
                             _detect_p300_devices, _find_ttnn_mesh_graph_descriptor)
    assert Path(T.__file__).resolve().is_relative_to(tree)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(tree / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_boltz2_{a.size}"
    one_fold, meta, state = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=a.fast,
                                         recycling_steps=None, write_pae=False, trace=None)[:3]
    out = {"tree": str(tree), "fast": a.fast, "size": a.size,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S+0000", time.gmtime())}
    out["cold_s"] = round(one_fold()[0], 3)
    out["warm_s"] = round(one_fold()[0], 3)

    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    one_fold()
    pr.disable()
    out["profiled_fold_s"] = round(time.perf_counter() - t0, 3)
    st = pstats.Stats(pr)
    rows = []
    for (fn, line, name), (cc, nc, tt, ct, _callers) in st.stats.items():
        rows.append({"func": f"{Path(fn).name}:{line}:{name}", "calls": nc,
                     "self_s": round(tt, 4), "cum_s": round(ct, 4)})
    rows.sort(key=lambda r: -r["self_s"])
    out["top_self"] = rows[:60]
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("tottime").print_stats(60)
    a.out.write_text(json.dumps(out, indent=1))
    a.out.with_suffix(".txt").write_text(buf.getvalue())
    print(f"warm {out['warm_s']} s, profiled {out['profiled_fold_s']} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
