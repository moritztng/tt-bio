#!/usr/bin/env python3
"""bxf-esmf: price a list of lever arms inside the full ESMFold2 fold on one Blackhole card.

    probe_arms.py --out <json> --arms "base0=,lut2=+ws_lut2,base1="

Each arm is `name=spec`, where `spec` edits the model's own mode set (`+x` arms, `-x` disarms) and an
empty spec is the mode set itself. Arms run in one process, warm median of 2 folds each, with the AICLK
sampled DURING every fold. Open and close with an empty arm so box drift is visible beside the deltas:
a delta smaller than that drift is a screen result, not a measurement.
"""
from __future__ import annotations
import argparse, hashlib, json, os, statistics, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))

ap = argparse.ArgumentParser()
ap.add_argument("--arms", required=True, help="comma-separated name=spec")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="esmfold2-fast")
ap.add_argument("--fast", action="store_true", default=True)
ap.add_argument("--normal", dest="fast", action="store_false")
ap.add_argument("--repeat", type=int, default=2)
args = ap.parse_args()
ARMS = [(a.split("=", 1)[0], a.split("=", 1)[1]) for a in args.arms.split(",")]

import torch, ttnn
torch.set_grad_enabled(False)
import clocksample
import tt_baseline as B
from tt_bio import tenstorrent as T
from tt_bio import esmfold2_runtime as ER
from tt_bio.main import _resolve_sampling_steps

B.SAMPLING_STEPS = _resolve_sampling_steps(None, args.model)
fixdir = REPO / "perf" / "size512" / "fixtures"
msa_dir = REPO / (".msa_rate_%s_512" % args.model)
one_fold, meta, state = B.build_fold(args.model, msa_dir, fixdir / "cdk2x2_512.yaml",
                                     fixdir / "cdk2x2_512.a3m", fast=args.fast)[:3]
dev = T.get_device()
struct_dir = Path(meta["struct_dir"])

timings = {}
def wrap_stage(obj, attr, label):
    orig = getattr(obj, attr)
    def wrapped(*a, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig(*a, **kw)
        ttnn.synchronize_device(dev)
        timings[label] = timings.get(label, 0.0) + (time.perf_counter() - t0)
        return out
    setattr(obj, attr, wrapped)

model = next((v for v in vars(state).values()
              if hasattr(v, "folding_trunk") and hasattr(v, "structure_head")), None)
if model is not None:
    wrap_stage(model.structure_head.m, "draw", "struct_draw")
    wrap_stage(model.confidence_head, "forward", "confidence_head")

base_set = T.parse_levers(ER.fold_levers(args.fast))
print("base set:", ",".join(sorted(base_set)), flush=True)

results = []
for name, spec in ARMS:
    if spec:
        cur = set(base_set)
        for tok in spec.replace("+", " +").replace("-", " -").split():
            if tok.startswith("+"): cur.add(tok[1:])
            elif tok.startswith("-"): cur.discard(tok[1:])
        os.environ["TT_BIO_LEVERS"] = ",".join(sorted(cur))
    else:
        os.environ.pop("TT_BIO_LEVERS", None)

    err = None
    reach0 = list(getattr(ER, "ZT_BG_STATS", [0, 0]))
    try:
        timings.clear()
        one_fold()
        ttnn.synchronize_device(dev)
        folds, stage_runs = [], []
        for _ in range(args.repeat):
            timings.clear()
            with clocksample.during(period=0.4) as clk:
                t0 = time.perf_counter()
                one_fold()
                ttnn.synchronize_device(dev)
                dt = time.perf_counter() - t0
            sclk = clk.summary() if hasattr(clk, "summary") else {}
            s0 = next(iter(sclk.values())) if sclk else {}
            cifs = sorted(struct_dir.glob("*.cif"))
            dig = hashlib.sha256(cifs[0].read_bytes()).hexdigest()[:16] if cifs else ""
            folds.append((dt, s0.get("median"), s0.get("min"), dig))
            stage_runs.append(dict(timings))
    except Exception as e:                      # one arm that throws must not lose the other arms
        err = "%s: %s" % (type(e).__name__, str(e)[:400])
        print("%-18s ERROR %s" % (name, err), flush=True)
        results.append({"name": name, "spec": spec, "error": err})
        continue

    dt_med = statistics.median(x[0] for x in folds)
    clk_med, clk_min, dig = folds[-1][1], folds[-1][2], folds[-1][3]
    st = stage_runs[-1]
    # [pool, inline] folds this arm cast its pair on: an arm that names ef2_zt_bg and still reads
    # inline never fired, and its flat wall would otherwise read as "the lever does not pay".
    zt = [b - a for a, b in zip(reach0, getattr(ER, "ZT_BG_STATS", [0, 0]))]
    print("%-18s wall=%6.3fs  clk=%s/%s  dig=%s  draw=%.3f  conf=%.3f  zt=%s"
          % (name, dt_med, clk_med, clk_min, dig, st.get("struct_draw", 0), st.get("confidence_head", 0), zt),
          flush=True)
    results.append({"name": name, "spec": spec, "wall_s": round(dt_med, 4),
                    "walls": [round(x[0], 4) for x in folds], "aiclk_median": clk_med,
                    "aiclk_min": clk_min, "digest": dig, "stages": st, "zt_bg": zt})

out_p = Path(args.out)
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(results, indent=2) + "\n")
print("WROTE", out_p, flush=True)
