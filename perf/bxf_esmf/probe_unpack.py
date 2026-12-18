#!/usr/bin/env python3
"""bxf-esmf: price and replace ESMFold2's packed-keep unpack (`_unpack_keep_dev`).

The host profile puts 15.0 % of the fold's main-thread CPU in this one helper: an int32 upload plus a
32-slab shift/and/typecast loop and a 32-way concat, ~1,100 ttnn ops a fold. This probe runs ONE real fold
to record the shapes and the per-call host time, then compares candidate one-shot unpacks against the
current one on those exact shapes, bit for bit.

    probe_unpack.py --out <json> [--model esmfold2-fast]

Correctness is the point, not the clock: it is safe to run on a loaded box. Every candidate reports
`equal` (bit-identical to the current helper), `ops` (ttnn calls) and its host time.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="esmfold2-fast")
args = ap.parse_args()

import torch, ttnn
torch.set_grad_enabled(False)
import tt_baseline as B
from tt_bio import tenstorrent as T
from tt_bio import esmfold2_runtime as ER
from tt_bio.main import _resolve_sampling_steps

out = {"model": args.model, "calls": [], "cands": {}}

calls, orig = [], ER._unpack_keep_dev
def timed(w, device, rows, drawn=None):
    t0 = time.perf_counter()
    r = orig(w, device, rows, drawn)
    calls.append({"shape": [int(d) for d in w.shape], "rows": int(rows),
                  "drawn": None if drawn is None else int(drawn),
                  "host_s": time.perf_counter() - t0})
    return r
ER._unpack_keep_dev = timed

B.SAMPLING_STEPS = _resolve_sampling_steps(None, args.model)
fixdir = REPO / "perf" / "size512" / "fixtures"
one_fold = B.build_fold(args.model, REPO / (".msa_rate_%s_512" % args.model),
                        fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m", fast=True)[0]
one_fold()  # one real fold, only to record the shapes and the per-call host time
ER._unpack_keep_dev = orig
out["calls"] = calls
if not calls:
    out["error"] = "the fold made no _unpack_keep_dev call: the packed keep path did not reach"
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["error"]))
    raise SystemExit(2)

shape = calls[0]["shape"]
rows, drawn = calls[0]["rows"], calls[0]["drawn"]
out["per_call_host_s"] = sum(c["host_s"] for c in calls) / len(calls)
out["calls_per_fold"] = len(calls)
print("shape %s rows=%s drawn=%s calls=%d host %.4f s/call"
      % (shape, rows, drawn, len(calls), out["per_call_host_s"]))

dev = T.get_device()
g = torch.Generator().manual_seed(7)
w = torch.randint(-(2 ** 31), 2 ** 31 - 1, shape, generator=g, dtype=torch.int32)

class Count:
    """ttnn call counter, by wrapping the names the candidates use."""
    def __init__(self, names):
        self.n, self.names, self.saved = 0, names, {}
    def __enter__(self):
        for nm in self.names:
            f = getattr(ttnn, nm)
            self.saved[nm] = f
            def wrap(*a, _f=f, **kw):
                self.n += 1
                return _f(*a, **kw)
            setattr(ttnn, nm, wrap)
        return self
    def __exit__(self, *e):
        for nm, f in self.saved.items():
            setattr(ttnn, nm, f)

WRAPPED = ("bitwise_right_shift", "bitwise_and", "typecast", "slice", "concat", "repeat",
           "from_torch", "to_layout", "ne", "deallocate")

def run(name, fn):
    rec = {}
    try:
        with Count(WRAPPED) as c:
            t0 = time.perf_counter()
            t = fn()
            ttnn.synchronize_device(dev)
            rec["host_s"] = time.perf_counter() - t0
            rec["ops"] = c.n
        rec["torch"] = t
    except Exception as e:  # a candidate ttnn cannot express is a result, not a crash
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
    out["cands"][name] = rec
    print(name, {k: v for k, v in rec.items() if k != "torch"})
    return rec

ref = run("current", lambda: ttnn.to_torch(ER._unpack_keep_dev(w, dev, rows, drawn)))
ref_t = ref.get("torch")

W = shape[1]
halves = ER._keep_rows(drawn or rows) // (ER._KEEP_BITS * W)
nslab = -(-rows // W)
shifts = torch.tensor([(i // halves) + (i % halves) * ER._KEEP_BITS for i in range(nslab)],
                      dtype=torch.int32).repeat_interleave(W)[:rows]

def one_shot(use_mask):
    """Every output row from one broadcast of the words: row r reads word row r % W, bit shifts[r]."""
    wt = T.upload(w, dtype=ttnn.int32, device=dev)
    rep = ttnn.repeat(wt, ttnn.Shape([1, nslab, 1, 1]))
    ttnn.deallocate(wt)
    if rows != nslab * W:
        end = [int(d) for d in rep.shape]
        end[1] = rows
        full, rep = rep, ttnn.slice(rep, [0, 0, 0, 0], end)
        ttnn.deallocate(full)
    if use_mask:  # AND with 1 << bit, then != 0
        pat = T.upload((torch.ones(rows, dtype=torch.int32) << shifts).reshape(1, rows, 1, 1),
                       dtype=ttnn.int32, device=dev)
        b = ttnn.bitwise_and(rep, pat)
        ttnn.deallocate(rep); ttnn.deallocate(pat)
        m = ttnn.ne(b, 0)
        ttnn.deallocate(b)
        r = m if m.dtype == ttnn.bfloat16 else ttnn.typecast(m, ttnn.bfloat16)
        if r is not m:
            ttnn.deallocate(m)
    else:  # per-row right shift, then AND with 1
        sh = T.upload(shifts.reshape(1, rows, 1, 1), dtype=ttnn.int32, device=dev)
        s = ttnn.bitwise_right_shift(rep, sh)
        ttnn.deallocate(rep); ttnn.deallocate(sh)
        b = ttnn.bitwise_and(s, 1)
        ttnn.deallocate(s)
        r = ttnn.typecast(b, ttnn.bfloat16)
        ttnn.deallocate(b)
    t = ttnn.to_torch(r)
    ttnn.deallocate(r)
    return t

run("oneshot_shift", lambda: one_shot(False))
run("oneshot_mask", lambda: one_shot(True))

for name, rec in out["cands"].items():
    t = rec.pop("torch", None)
    if t is not None and ref_t is not None and name != "current":
        rec["equal"] = bool(torch.equal(t.float(), ref_t.float()))
        rec["maxdiff"] = float((t.float() - ref_t.float()).abs().max())
out["cands"]["current"].pop("torch", None)
Path(args.out).write_text(json.dumps(out, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in out["cands"].items()}, indent=1))
