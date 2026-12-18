"""bxf-esmf: upper bound of a confidence-head trace on ESMFold2(-Fast), priced by arithmetic.

A replayed trace removes the head's host dispatch and nothing else, so its win is bounded by the main thread's CPU
time inside the head (thread_time; it also counts any spin inside syncs, so it is an upper bound). The head's wall
is measured synced on both sides. Warm folds only; AICLK sampled during each fold."""
import argparse, json, os, statistics, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="esmfold2-fast", choices=("esmfold2", "esmfold2-fast"))
ap.add_argument("--fast", action="store_true")
ap.add_argument("--warm", type=int, default=4)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--profile", action="store_true", help="cProfile the head on the last warm fold")
a = ap.parse_args()
tree = Path(__file__).resolve().parents[2]
for p in (tree, tree / "scripts" / "gpu_vs_tt", tree / "perf"):
    sys.path.insert(0, str(p))
import ttnn
import torch
import tt_bio.tenstorrent as T
import tt_baseline as B
import clocksample
from tt_bio.main import _resolve_sampling_steps

B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)
fix = tree / "perf" / "size512" / "fixtures"
one_fold, meta = B.build_fold(a.model, tree / f".msa_conf_{a.model}_512", fix / "cdk2x2_512.yaml",
                              fix / "cdk2x2_512.a3m", fast=a.fast)[:2]
one_fold()  # cold, and it builds the model if the build is lazy
dev = T.get_device()
rows = []


def find_model():
    import gc
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.nn.Module) and hasattr(o, "confidence_head") and hasattr(o, "_run_one_loop"):
                return o
        except Exception:
            pass


model = find_model()
assert model is not None, 'no ESMFold2 model object found'
orig = model.confidence_head.forward
cur = {}


def wrapped(*args, **kw):
    ttnn.synchronize_device(dev)
    prof = None
    if a.profile and cur.get("last"):
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
    w0, c0 = time.perf_counter(), time.thread_time()
    out = orig(*args, **kw)
    if prof:
        prof.disable()
        import pstats, io
        sio = io.StringIO()
        pstats.Stats(prof, stream=sio).sort_stats("tottime").print_stats(25)
        a.out.with_suffix(".prof.txt").write_text(sio.getvalue())
    c1 = time.thread_time()
    ttnn.synchronize_device(dev)
    cur.setdefault("calls", []).append({"wall": time.perf_counter() - w0, "cpu_to_return": c1 - c0})
    return out


model.confidence_head.forward = wrapped
for i in range(a.warm):
    cur.clear()
    cur['last'] = i == a.warm - 1
    with clocksample.during(period=0.5) as clk:
        fold_s, _ = one_fold()
    cs = clk.summary().get(0) or {}
    rows.append({"fold_s": fold_s, "aiclk_median": cs.get("median"), "aiclk_min": cs.get("min"),
                 "head": list(cur.get("calls", []))})
    print(json.dumps(rows[-1]), flush=True)
wall = statistics.median(sum(c["wall"] for c in r["head"]) for r in rows)
cpu = statistics.median(sum(c["cpu_to_return"] for c in r["head"]) for r in rows)
res = {"model": a.model, "fast": a.fast, "fold_s_median": statistics.median(r["fold_s"] for r in rows),
       "head_wall_median": wall, "head_cpu_median": cpu, "calls_per_fold": len(rows[0]["head"]), "rows": rows}
a.out.write_text(json.dumps(res, indent=1))
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
