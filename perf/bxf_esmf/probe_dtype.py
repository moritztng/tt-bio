#!/usr/bin/env python3
"""bxf-esmf: what dtype does ESMFold2's bmm_res actually pack, with the x8 levers armed?

    probe_dtype.py --out <json> [--levers +trimul_x8+pair_x8t]

`back_x8_ok` returns true on all 628 calls with `trimul_x8` armed, yet the CIF is bit-identical to the base.
The gate's verdict is not the dtype, so this counts the `out_dtype` every `bmm_res.matmul` runs with, and the
`b8` argument beside it, over one fold. Untimed: any free Blackhole chip answers it.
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
ap.add_argument("--levers", default="+trimul_x8+pair_x8t")
ap.add_argument("--model", default="esmfold2-fast")
ap.add_argument("--normal", dest="fast", action="store_false")
ap.set_defaults(fast=True)
args = ap.parse_args()

import torch, ttnn
torch.set_grad_enabled(False)
import tt_baseline as B
from tt_bio import tenstorrent as T
from tt_bio import esmfold2_runtime as ER
from tt_bio import bmm_res as BR
from tt_bio.main import _resolve_sampling_steps

cur = set(T.parse_levers(ER.fold_levers(args.fast)))
for tok in args.levers.replace("+", " +").replace("-", " -").split():
    (cur.add if tok[0] == "+" else cur.discard)(tok[1:])
os.environ["TT_BIO_LEVERS"] = ",".join(sorted(cur))
print("armed:", os.environ["TT_BIO_LEVERS"], flush=True)

COUNT = collections.Counter()
_orig = BR.matmul
def matmul(a, b, *rest, **kw):
    COUNT["calls"] += 1
    COUNT["out_dtype=%s" % kw.get("out_dtype", "default-bf16")] += 1
    COUNT["b8=%s" % kw.get("b8", "None")] += 1
    out = _orig(a, b, *rest, **kw)
    try:
        COUNT["returned=%s" % out.dtype] += 1
    except Exception:
        pass
    return out
BR.matmul = matmul

B.SAMPLING_STEPS = _resolve_sampling_steps(None, args.model)
fixdir = REPO / "perf" / "size512" / "fixtures"
msa_dir = REPO / (".msa_rate_%s_512" % args.model)
one_fold, meta, state = B.build_fold(args.model, msa_dir, fixdir / "cdk2x2_512.yaml",
                                     fixdir / "cdk2x2_512.a3m", fast=args.fast)[:3]
dev = T.get_device()
COUNT.clear()
one_fold()
ttnn.synchronize_device(dev)
rec = {"levers_arg": args.levers, "fast": args.fast, "counts": {str(k): v for k, v in COUNT.items()},
       "bres_b8_default": str(getattr(BR, "BRES_B8", None)), "chip": os.environ.get("TT_VISIBLE_DEVICES")}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(rec, indent=2) + "\n")
print(json.dumps(rec, indent=2), flush=True)
