#!/usr/bin/env python3
"""bxf-esmf: price the IL=16 bfp8 T1 gather inside the full fold, alone and on the candidate stack.

Arms run in one process on one BH card (page cell, 512-aa cdk2x2, esmfold2-fast --fast). Warm median of 2
folds per arm with the AICLK sampled DURING each fold; a bracketing base0/base1 pair measures drift.
"""
from __future__ import annotations
import hashlib, json, os, statistics, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))

import torch, ttnn
torch.set_grad_enabled(False)
import clocksample
import tt_baseline as B
from tt_bio import tenstorrent as T
from tt_bio import trimul_tail as TT
from tt_bio import esmfold2_runtime as ER
from tt_bio.main import _resolve_sampling_steps

B.SAMPLING_STEPS = _resolve_sampling_steps(None, "esmfold2-fast")
fixdir = REPO / "perf" / "size512" / "fixtures"
tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
msa_dir = REPO / ".msa_rate_esmfold2-fast_512"

one_fold, meta, state = B.build_fold("esmfold2-fast", msa_dir, tgt, a3m, fast=True)[:3]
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

model = getattr(state, "esmfold2_model", None) or getattr(state, "model", None)
if model is None:
    for k, v in vars(state).items():
        if hasattr(v, "folding_trunk") and hasattr(v, "structure_head"):
            model = v
            break
if model is not None:
    wrap_stage(model.structure_head.m, "draw", "struct_draw")
    wrap_stage(model.confidence_head, "forward", "confidence_head")

base_set = T.parse_levers(ER.fold_levers(True))
print("base BH fast set:", ",".join(sorted(base_set)), flush=True)

STACK = "+ws_lut2+ws_psilu+trimul_bres_hifi2"
IL16 = "+trimul_t1b8+trimul_t1b8_il16"
ARMS = [
    ("base0", "", False),
    ("il16", IL16, False),
    ("stack", STACK, False),
    ("stack_il16", STACK + IL16, False),
    ("stack_il16_rr", STACK + IL16, True),
    ("base1", "", False),
]

results = []
for name, spec, rr in ARMS:
    if spec:
        cur = set(base_set)
        for tok in spec.replace("+", " +").replace("-", " -").split():
            if tok.startswith("+"): cur.add(tok[1:])
            elif tok.startswith("-"): cur.discard(tok[1:])
        os.environ["TT_BIO_LEVERS"] = ",".join(sorted(cur))
    else:
        os.environ.pop("TT_BIO_LEVERS", None)
    TT.T1_RR = bool(rr)

    timings.clear()
    one_fold()
    ttnn.synchronize_device(dev)

    folds = []
    stage_runs = []
    for r in range(2):
        timings.clear()
        with clocksample.during(period=0.4) as clk:
            t0 = time.perf_counter()
            res = one_fold()
            ttnn.synchronize_device(dev)
            dt = time.perf_counter() - t0
        sclk = clk.summary() if hasattr(clk, "summary") else {}
        s0 = next(iter(sclk.values())) if sclk else {}
        cifs = sorted(struct_dir.glob("*.cif"))
        dig = hashlib.sha256(cifs[0].read_bytes()).hexdigest()[:16] if cifs else ""
        folds.append((dt, s0.get("median"), s0.get("min"), dig))
        stage_runs.append(dict(timings))
    dt_med = statistics.median(x[0] for x in folds)
    clk_med, clk_min, dig = folds[-1][1], folds[-1][2], folds[-1][3]
    st = stage_runs[-1]
    print(f"{name:16s} wall={dt_med:6.3f}s  clk={clk_med}/{clk_min}  dig={dig}  "
          f"draw={st.get('struct_draw',0):.3f}  conf={st.get('confidence_head',0):.3f}", flush=True)
    results.append({"name": name, "spec": spec, "t1_rr": rr, "wall_s": round(dt_med, 4),
                    "walls": [round(x[0], 4) for x in folds], "aiclk_median": clk_med,
                    "aiclk_min": clk_min, "digest": dig, "stages": st})

out_p = REPO / "artifacts" / "bxf-esmf" / "probe_t1b8_chain.json"
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(results, indent=2) + "\n")
print("WROTE", out_p, flush=True)
