#!/usr/bin/env python3
"""Screen untested already-built levers on ESMFold2-Fast --fast (512-aa cdk2x2) on one BH card.

Measures warm fold wall time, in-fold AICLK, CIF digest, pLDDT, and synced coarse stage timings.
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
print("model found:", model is not None, "w12:", model.folding_trunk.m.module.blocks[0].transition.weights["1.weight"].shape if model else None, flush=True)
if model is not None:
    wrap_stage(model.structure_head.m, "draw", "struct_draw")
    wrap_stage(model.structure_head.m, "prepare", "struct_prepare")
    wrap_stage(model.confidence_head, "forward", "confidence_head")

orig_unpack = ER._unpack_keep_dev
def timed_unpack(*a, **kw):
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    out = orig_unpack(*a, **kw)
    ttnn.synchronize_device(dev)
    timings["unpack_keep_dev"] = timings.get("unpack_keep_dev", 0.0) + (time.perf_counter() - t0)
    return out
ER._unpack_keep_dev = timed_unpack

orig_upload = T.upload
def timed_upload(*a, **kw):
    t0 = time.perf_counter()
    out = orig_upload(*a, **kw)
    timings["T.upload_host"] = timings.get("T.upload_host", 0.0) + (time.perf_counter() - t0)
    return out
T.upload = timed_upload

base_set = T.parse_levers(ER.fold_levers(True))

ARMS = [
    ("base0", ""),
    ("atom_l1", "+atom_l1"),
    ("ef2_atom_rope", "+ef2_atom_rope"),
    ("dit_shoist", "+dit_shoist"),
    ("trimul_bres_hifi2", "+trimul_bres_hifi2"),
    ("ws_lut2", "+ws_lut2"),
    ("ws_psilu", "+ws_psilu"),
    ("ws_lut2+psilu", "+ws_lut2+ws_psilu"),
    ("dit_hifi2", "+dit_hifi2"),
    ("dit_b8", "+dit_b8"),
    ("lm_fast", "-lm_sdpa_stock-lm_ln_stock-lm_qk_chain-lm_gate_ng-lm_k64-lm_linear"),
    ("combo_be", "+atom_l1+ef2_atom_rope"),
    ("combo_all", "+atom_l1+ef2_atom_rope+dit_shoist+trimul_bres_hifi2+ws_lut2+ws_psilu"),
    ("base1", ""),
]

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
        med_clk = next(iter(sclk.values())).get("median") if sclk else None
        cifs = sorted(struct_dir.glob("*.cif"))
        dig = hashlib.sha256(cifs[0].read_bytes()).hexdigest()[:16] if cifs else ""
        folds.append((dt, med_clk, dig, res.get("plddt") if isinstance(res, dict) else None))
        stage_runs.append(dict(timings))
    dt_med = statistics.median(x[0] for x in folds)
    clk_med = folds[-1][1]
    dig = folds[-1][2]
    st = stage_runs[-1]
    print(f"{name:20s} wall={dt_med:6.3f}s  clk={clk_med}  dig={dig}  "
          f"draw={st.get('struct_draw',0):.3f}  conf={st.get('confidence_head',0):.3f}  "
          f"unpack={st.get('unpack_keep_dev',0):.3f}  up_h={st.get('T.upload_host',0):.3f}", flush=True)
    results.append({"name": name, "spec": spec, "wall_s": round(dt_med, 4), "aiclk": clk_med, "digest": dig, "stages": st})

out_p = REPO / "artifacts" / "bxf-esmf" / "probe_fold_levers.json"
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(results, indent=2) + "\n")
print("WROTE", out_p, flush=True)
