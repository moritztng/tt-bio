#!/usr/bin/env python3
"""bxf-esmf: WHY do the bfp8-output levers decline inside ESMFold2?

    probe_decline.py --out <json> [--levers +trimul_x8+pair_x8t+trimul_bres_b8]

The whextra screen (2026-12-18) armed six `_WH_FAST_EXTRA` levers one at a time and every arm came back with
the base CIF digest, including three that change a matmul's output dtype. A lever that fires cannot leave the
CIF bit-identical, so they are silent declines, not flat levers. This counts the sub-conditions of the gates
they decline at, over one fold, and dumps the tail's own REJECTS table beside them. Untimed on purpose: it
answers a yes/no question and can run on any free Blackhole chip.
"""
from __future__ import annotations
import argparse, collections, json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="esmfold2-fast")
ap.add_argument("--levers", default="+trimul_x8+pair_x8t+trimul_bres_b8")
ap.add_argument("--normal", dest="fast", action="store_false")
ap.set_defaults(fast=True)
args = ap.parse_args()

import torch, ttnn
torch.set_grad_enabled(False)
import tt_baseline as B
from tt_bio import tenstorrent as T
from tt_bio import esmfold2_runtime as ER
from tt_bio import reblock_permute as RP
from tt_bio import trimul_tail as TL
from tt_bio import ops
from tt_bio.main import _resolve_sampling_steps

# Arm BEFORE build_fold: a lever read while the graph is built never sees a set armed after it.
cur = set(T.parse_levers(ER.fold_levers(args.fast)))
for tok in args.levers.replace("+", " +").replace("-", " -").split():
    (cur.add if tok[0] == "+" else cur.discard)(tok[1:])
os.environ["TT_BIO_LEVERS"] = ",".join(sorted(cur))
print("armed set:", os.environ["TT_BIO_LEVERS"], flush=True)

COUNT = collections.Counter()

_orig_back = RP.back_x8_ok
def back_x8_ok(memory_config, batch: int = 2):
    on = (T.lever("pair_x8") and T.lever("pair_batch")) if batch > 1 else T.lever("trimul_x8")
    conds = {
        "lever_on": bool(on),
        "pbpk": bool(RP._pbpk()),
        "enabled_back": bool(RP._ENABLED_BACK),
        "not_taping": not ops.taping(),
        "dram": memory_config.buffer_type == ttnn.BufferType.DRAM,
        "interleaved": memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED,
    }
    out = _orig_back(memory_config, batch)
    COUNT["back_x8_ok:calls"] += 1
    COUNT["back_x8_ok:" + ("true" if out else "false")] += 1
    for k, v in conds.items():
        if not v:
            COUNT["back_x8_ok:FAIL:" + k] += 1
    return out
RP.back_x8_ok = back_x8_ok

_orig_elig = RP.eligible_back
def eligible_back(x, memory_config, taped_ok: bool = False, into: bool = False):
    out = _orig_elig(x, memory_config, taped_ok, into)
    COUNT["eligible_back:calls"] += 1
    COUNT["eligible_back:" + ("true" if out else "false")] += 1
    if not out:
        COUNT["eligible_back:shape:" + "x".join(str(int(d)) for d in x.padded_shape)] += 1
    return out
RP.eligible_back = eligible_back

B.SAMPLING_STEPS = _resolve_sampling_steps(None, args.model)
fixdir = REPO / "perf" / "size512" / "fixtures"
msa_dir = REPO / (".msa_rate_%s_512" % args.model)
one_fold, meta, state = B.build_fold(args.model, msa_dir, fixdir / "cdk2x2_512.yaml",
                                     fixdir / "cdk2x2_512.a3m", fast=args.fast)[:3]
dev = T.get_device()
rej0 = dict(getattr(TL, "REJECTS", {}))
one_fold()
ttnn.synchronize_device(dev)

rej = {k: v - rej0.get(k, 0) for k, v in dict(getattr(TL, "REJECTS", {})).items()
       if v - rej0.get(k, 0) > 0}
rec = {"model": args.model, "fast": args.fast, "levers": sorted(cur),
       "counts": dict(COUNT), "tail_rejects": rej,
       "live": {n: bool(T.lever(n)) for n in ("trimul_x8", "pair_x8t", "trimul_bres_b8",
                                              "trimul_t2fold", "trimul_gin_w8", "trunk_hifi2")}}
out_p = Path(args.out)
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(rec, indent=2) + "\n")
print(json.dumps(rec, indent=2)[:4000], flush=True)
print("WROTE", out_p, flush=True)
