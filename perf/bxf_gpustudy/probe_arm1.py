#!/usr/bin/env python3
"""bxf-gpustudy: price ONE lever arm in its own process, armed BEFORE the fold is built.

    probe_arm1.py --out <json> --label x8t --levers +trimul_x8+pair_x8t

`probe_arms.py` builds once and re-arms between arms. Levers that are read while the graph is built (or
captured into a tape on the first fold) never see that later edit, so such an arm screens as a silent null:
same wall, same digest. This builds per arm instead. One process, one arm, warm median of `--repeat` folds,
AICLK sampled DURING each fold.
"""
from __future__ import annotations
import argparse, hashlib, json, os, statistics, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--levers", default="")
ap.add_argument("--model", default="esmfold2-fast")
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--dmabl", type=int, default=0,
                help="trimul_tail.T2_DMABL, set before the build: 1 skips T2CM's L1 gather reads, "
                     "2 its stage DRAM reads, 3 both. The values are wrong; this prices the two halves.")
ap.add_argument("--t2abl", type=int, default=0,
                help="trimul_tail.T2_ABL, set before the build: bits 1 LN, 2 p GEMM, 4 gate GEMM + sigmoid, 8 epilogue. Prices T2CM's COMPUTE phases in the fold the way --dmabl priced its data movement. Values move; diagnostic only.")
ap.add_argument("--t1abl", type=int, default=0,
                help="trimul_tail.T1_ABL (kernels/trimul_in_t1), set before the build: 1 LN, 2 g_out matmul, "
                     "4 [a|b] matmuls, 8 gate multiply, 512 sigmoid, 16 z reads, 32 writer gather, 64 writer writes. "
                     "Values move; diagnostic only. (GIN_MOVE_ABL never fired: ESMFold2 does not run gin_moved.)")
ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                help="set a trimul_tail module knob before the build (python literal), e.g. T1_NB=8. "
                     "Repeatable. For the bit-exact A/B knobs; the digest says whether it fired.")
ap.add_argument("--memo-unpack", action="store_true",
                help="PRICING ONLY: the warm fold's `_unpack_keep_dev` masks are kept and every later fold gets a "
                     "ttnn.clone of the k-th one (same seed, same words, so the digest must match base). Upper bound "
                     "of a fused unpack-and-multiply kernel: removes the 32-slab loop and the concat, keeps a copy.")
ap.add_argument("--normal", dest="fast", action="store_false")
ap.set_defaults(fast=True)
args = ap.parse_args()

import torch, ttnn
torch.set_grad_enabled(False)
import clocksample
import tt_baseline as B
from tt_bio import tenstorrent as T
from tt_bio import esmfold2_runtime as ER
from tt_bio.main import _resolve_sampling_steps
from tt_bio import trimul_tail as _trimul_tail_mod

if args.dmabl:
    _trimul_tail_mod.T2_DMABL = args.dmabl
if args.t2abl:
    _trimul_tail_mod.T2_ABL = args.t2abl
if args.t1abl:
    _trimul_tail_mod.T1_ABL = args.t1abl  # ESMFold2 runs the multicast T1 (T1_MC_STATS), not gin_moved
import ast as _ast
from tt_bio import pair_swiglu_ws as _pair_ws_mod, bmm_res as _bmm_res_mod, esmfold2 as _esmfold2_mod
_SET_MODS = {
    "trimul_tail": _trimul_tail_mod,
    "pair_swiglu_ws": _pair_ws_mod,
    "bmm_res": _bmm_res_mod,
    "esmfold2": _esmfold2_mod,
    "tenstorrent": T,
    "esmfold2_runtime": ER,
}
for _kv in args.set:
    _k, _v = _kv.split("=", 1)
    _mn, _at = _k.split(".", 1) if "." in _k else ("trimul_tail", _k)
    _mod = _SET_MODS[_mn]
    assert hasattr(_mod, _at), f"{_mn} has no knob {_at}"
    setattr(_mod, _at, _ast.literal_eval(_v))

cur = set(T.parse_levers(ER.fold_levers(args.fast)))
for tok in args.levers.replace("+", " +").replace("-", " -").split():
    (cur.add if tok[0] == "+" else cur.discard)(tok[1:])
os.environ["TT_BIO_LEVERS"] = ",".join(sorted(cur))

B.SAMPLING_STEPS = _resolve_sampling_steps(None, args.model)
fixdir = REPO / "perf" / "size512" / "fixtures"
msa_dir = REPO / (".msa_rate_%s_512" % args.model)
one_fold, meta, state = B.build_fold(args.model, msa_dir, fixdir / "cdk2x2_512.yaml",
                                     fixdir / "cdk2x2_512.a3m", fast=args.fast)[:3]
dev = T.get_device()
struct_dir = Path(meta["struct_dir"])

MEMO = {"k": 0, "masks": [], "hits": 0}
if args.memo_unpack:
    _real_unpack = ER._unpack_keep_dev

    def _memo_unpack(w, device, rows, drawn=None):
        k = MEMO["k"]
        MEMO["k"] += 1
        if k < len(MEMO["masks"]):
            MEMO["hits"] += 1
            return ttnn.clone(MEMO["masks"][k], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m = _real_unpack(w, device, rows, drawn)
        MEMO["masks"].append(ttnn.clone(m, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        return m
    ER._unpack_keep_dev = _memo_unpack
one_fold()                                   # warm: JIT, caches, first tape capture
ttnn.synchronize_device(dev)
folds = []
for _ in range(args.repeat):
    MEMO["k"] = 0
    with clocksample.during(period=0.4) as clk:
        t0 = time.perf_counter()
        res = one_fold()
        ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t0
    # build_fold's one_fold returns (seconds, metrics); metrics carries plddt/ptm.
    met = res[1] if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict) else (res if isinstance(res, dict) else {})
    sclk = clk.summary() if hasattr(clk, "summary") else {}
    s0 = next(iter(sclk.values())) if sclk else {}
    cifs = sorted(struct_dir.glob("*.cif"))
    dig = hashlib.sha256(cifs[0].read_bytes()).hexdigest()[:16] if cifs else ""
    plddt = met.get("plddt")
    ptm = met.get("ptm")
    folds.append({"wall_s": round(dt, 4), "aiclk_median": s0.get("median"),
                  "aiclk_min": s0.get("min"), "digest": dig, "plddt": plddt, "ptm": ptm})

rec = {"label": args.label, "levers_arg": args.levers, "dmabl": args.dmabl, "t2abl": args.t2abl, "t1abl": args.t1abl, "set": args.set, "t1_stats": {k: list(getattr(_trimul_tail_mod, k, [])) for k in ("T1_STATS", "T1_MC_STATS", "T1_FG_STATS", "T2CM_STATS", "T2PK_STATS")}, "t1_dm_8_16_8": [list(_trimul_tail_mod.t1_dm((8, 16, 8), m, True, b8=True)) for m in (False, True)], "memo_unpack": [args.memo_unpack, len(MEMO["masks"]), MEMO["hits"]], "conf_flat": list(getattr(ER, "CONF_FLAT_STATS", [])), "t2pk_why": dict(getattr(_trimul_tail_mod, "T2PK_WHY", {})), "model": args.model, "fast": args.fast,
       "levers_live": sorted(cur), "folds": folds,
       "wall_median_s": round(statistics.median(f["wall_s"] for f in folds), 4),
       "digest": folds[-1]["digest"], "host": os.uname().nodename,
       "chip": os.environ.get("TT_VISIBLE_DEVICES"), "loadavg": [round(x, 2) for x in os.getloadavg()], "t_unix": time.time()}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(rec, indent=2) + "\n")
rec["plddt"] = folds[-1].get("plddt")
rec["ptm"] = folds[-1].get("ptm")
rec["dev_pair_state"] = list(getattr(ER, "DEV_PAIR_STATE_STATS", []))
rec["dev_lm_dropout"] = list(getattr(ER, "DEV_LM_DROPOUT_STATS", []))
Path(args.out).write_text(json.dumps(rec, indent=2) + "\n")
print("%-14s wall=%6.3fs  clk=%s/%s  plddt=%s  ptm=%s  dig=%s  rng=%s/%s" % (
      args.label, rec["wall_median_s"], folds[-1]["aiclk_median"], folds[-1]["aiclk_min"],
      rec["plddt"], rec["ptm"], rec["digest"], rec["dev_pair_state"], rec["dev_lm_dropout"]), flush=True)
