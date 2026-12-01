"""dit_gres on Blackhole: the token DiT's two gated residuals `resid + gate * (x @ w)` in the projection's epilogue
(tt_bio/mm_gres, fp32 SFPU epilogue), against today's path (DitLowp.linear writing its out format, fp32 here, then addcmul_at reading the
hoisted gate window in place). OpenDDE v2's formats under BH_NORMAL_LEVERS: bf16 operands, HiFi2, fp32 accumulation, an
fp32 stream, the gate a 768-column window of the hoisted [1, NP, 36864] fp32 gates shared by the M samples.

Sites: o24 (attention output projection, K 768), o32 (on padded head lanes, K 1024), b48 (transition b, K 1536).
Every arm against float64 of the same device operands (rel_rms, max_err), then ms a call (median of --reps rounds of
--calls calls between two synchronizes), arms interleaved, AICLK sampled every 0.2 s during the timed rounds.

    TT_VISIBLE_DEVICES=N timeout 1200 python perf/opendde_v2/wcdres/unit.py --out unit.jsonl [--tokens 256,512,1024]
"""
import argparse
import glob
import json
import statistics
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="256,512,1024")
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--sites", default="o24,o32,b48")
ap.add_argument("--blocks", default="4,2,4,1,4;2,2,4,1,4;8,2,4,1,4;4,2,8,1,4;4,1,4,1,4;4,4,4,1,4;4,2,4,2,2;8,2,8,2,2")
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--calls", type=int, default=10)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import tenstorrent as T, opendde, mm_gres

dev = T.get_device()
T._LEVERS = frozenset(opendde.BH_NORMAL_LEVERS) | {"dit_gres"}
CKC = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
LP = T.dit_lowp(ttnn.float32, CKC)
assert LP is not None and LP.k1, LP   # LP.out is the stream format (fp32 here)
SITES = {"o24": 768, "o32": 1024, "b48": 1536}
gen = torch.Generator().manual_seed(0)


def aiclk():
    out = []
    for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            out.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return out


class Sampler:
    def __enter__(self):
        self.s, self.stop = [], threading.Event()

        def loop():
            while not self.stop.wait(0.2):
                self.s.append(aiclk())
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()

    def summary(self):
        v = [max(x) for x in self.s if x]
        return {"median": statistics.median(v), "min": min(v), "n": len(v)} if v else None


def up(t, dt):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)


def case(tokens, site):
    M, D, K = A.samples, 768, SITES[site]
    j = 7                                                     # some block's window in the hoisted gates
    x = torch.randn(M, tokens, K, generator=gen).bfloat16()
    w = (torch.randn(K, D, generator=gen) / K ** 0.5).bfloat16()
    resid = torch.randn(M, tokens, D, generator=gen)
    gates = torch.sigmoid(torch.randn(1, tokens, 48 * D, generator=gen))
    xt, wt, rt, gt = up(x, ttnn.bfloat16), up(w, ttnn.bfloat16), up(resid, ttnn.float32), up(gates, ttnn.float32)
    win = T._ColWin(gt, j * D, D)
    # float64 of the device operands (bf16 x, w; fp32 resid and gate as stored)
    g64 = ttnn.to_torch(gt).double()[..., j * D:(j + 1) * D]
    ref = ttnn.to_torch(rt).double() + g64 * (ttnn.to_torch(xt).double() @ ttnn.to_torch(wt).double())

    def today():
        y = LP.linear(xt, wt, dtype=LP.out)
        o = T._win_addcmul(rt, y, win)
        ttnn.deallocate(y)
        return o

    arms = [("today", today)]
    for b in A.blocks.split(";"):
        blk = tuple(int(v) for v in b.split(","))
        arms.append((f"gres{blk}", lambda blk=blk: mm_gres.matmul_gate_add(xt, wt, None, tuple(win), rt, blk,
                                                                          T.COMPUTE_GRID_MAIN, LP.ckc)))
    rec = {"tokens": tokens, "site": site, "M": M, "K": K, "arms": {}}
    live = []
    for lab, fn in arms:
        try:
            o = fn()
            if o is None:
                rec["arms"][lab] = {"err": "declined"}
                continue
            d = ttnn.to_torch(o).double() - ref
            ttnn.deallocate(o)
            rec["arms"][lab] = {"rel_rms": float(d.norm() / ref.norm()), "max_err": float(d.abs().max())}
            live.append((lab, fn))
        except Exception as exc:  # noqa: BLE001  a refused program is a data point
            rec["arms"][lab] = {"err": str(exc).splitlines()[0][:200]}

    def tn(fn):
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        for _ in range(A.calls):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t) / A.calls

    for _, fn in live:
        tn(fn)
    ts = {lab: [] for lab, _ in live}
    with Sampler() as s:
        for _ in range(A.reps):
            for lab, fn in live:
                ts[lab].append(tn(fn))
    for lab in ts:
        rec["arms"][lab]["ms"] = round(1e3 * statistics.median(ts[lab]), 4)
    rec["aiclk"] = s.summary()
    tod = rec["arms"].get("today", {})
    best = min(((v["ms"], k) for k, v in rec["arms"].items() if k != "today" and "ms" in v), default=None)
    rec["best"] = best
    if best and "ms" in tod:
        b = rec["arms"][best[1]]
        rec["verdict"] = {"save_ms": round(tod["ms"] - best[0], 4),
                          "err_ratio": round(b["rel_rms"] / tod["rel_rms"], 4)}
    for t in (xt, wt, rt, gt):
        ttnn.deallocate(t)
    print(json.dumps({k: rec[k] for k in ("tokens", "site", "best", "aiclk") if k in rec} | {"v": rec.get("verdict"),
          "today": tod}), flush=True)
    return rec


with open(A.out, "a") as f:
    for tok in (int(t) for t in A.tokens.split(",")):
        for site in A.sites.split(","):
            f.write(json.dumps(case(tok, site)) + "\n")
            f.flush()
