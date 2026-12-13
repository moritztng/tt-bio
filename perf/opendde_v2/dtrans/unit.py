"""Blackhole DiT matmul sites, block and gate-format arms against the served program (state/opendde-v2/WC/DTRANS.md).

gres sites (o32: attention output projection on padded head lanes, K 1024; b48: transition b, K 1536):
`resid + gate * (x @ w)` through tt_bio/mm_gres at each --blocks entry, with the gate window fp32 (served) and bf16.
qkvg site: the fused q|k|v|g projection [M, 768] x [768, 4096] -> bf16 through minimal_matmul at each --qblocks entry.
The first block of each list is the served one. Every arm against float64 of the device operands with the gate as
the model computes it (fp32), so a bf16 gate's rounding is in its error. ms a call = median of --reps rounds of
--calls calls between two synchronizes, arms interleaved, AICLK sampled every 0.2 s during the timed rounds.

    TT_VISIBLE_DEVICES=N timeout 1500 python perf/opendde_v2/dtrans/unit.py --out unit.jsonl [--rows 512,1024,2048]
"""
import argparse
import glob
import json
import statistics
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="512,1024,2048")
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--sites", default="o32,b48,qkvg")
ap.add_argument("--blocks", default="4,4,4,1,4;4,4,3,1,3;8,4,3,1,3;8,8,3,1,3;16,8,3,1,3;8,16,3,1,3")
ap.add_argument("--qblocks", default="served;4,2,16,2,2;8,2,4,2,2;8,2,16,2,2;8,4,16,2,2;8,2,8,2,2;8,4,4,2,2")
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--calls", type=int, default=20)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import tenstorrent as T, opendde, mm_gres

dev = T.get_device()
T._LEVERS = frozenset(opendde.BH_NORMAL_LEVERS) | {"dit_gres", "apb_qkvg"}
CKC = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
LP = T.dit_lowp(ttnn.float32, CKC)
assert LP is not None and LP.k1, LP
GRES_K = {"o32": 1024, "b48": 1536}
D = 768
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
        self.s, self.stop = [aiclk()], threading.Event()

        def loop():
            while not self.stop.wait(0.2):
                self.s.append(aiclk())
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()
        self.s.append(aiclk())

    def summary(self):
        v = [max(x) for x in self.s if x]
        return {"median": statistics.median(v), "min": min(v), "n": len(v)} if v else None


def up(t, dt):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)


def blocks(spec):
    return [b if b == "served" else tuple(int(v) for v in b.split(",")) for b in spec.split(";")]


def gres_arms(rows, site):
    M, K, j = A.samples, GRES_K[site], 7
    x = torch.randn(M, rows, K, generator=gen).bfloat16()
    w = (torch.randn(K, D, generator=gen) / K ** 0.5).bfloat16()
    gates = torch.sigmoid(torch.randn(1, rows, 48 * D, generator=gen))
    xt, wt, rt = up(x, ttnn.bfloat16), up(w, ttnn.bfloat16), up(torch.randn(M, rows, D, generator=gen), ttnn.float32)
    g32, g16 = up(gates, ttnn.float32), up(gates, ttnn.bfloat16)
    ref = (ttnn.to_torch(rt).double() + ttnn.to_torch(g32).double()[..., j * D:(j + 1) * D]
           * (ttnn.to_torch(xt).double() @ ttnn.to_torch(wt).double()))
    arms = []
    for blk in blocks(A.blocks):
        for lab, g in (("g32", g32), ("g16", g16)):
            arms.append((f"{lab}{blk}", lambda blk=blk, g=g: mm_gres.matmul_gate_add(
                xt, wt, None, tuple(T._ColWin(g, j * D, D)), rt, blk, T.COMPUTE_GRID_MAIN, LP.ckc)))
    return arms, ref, (xt, wt, rt, g32, g16)


def qkvg_arms(rows):
    M, N = A.samples, 4096
    x = torch.randn(M, rows, D, generator=gen).bfloat16()
    w = (torch.randn(D, N, generator=gen) / D ** 0.5).bfloat16()
    xt, wt = up(x, ttnn.bfloat16), up(w, ttnn.bfloat16)
    ref = ttnn.to_torch(xt).double() @ ttnn.to_torch(wt).double()
    gx, gy = T.COMPUTE_GRID_MAIN

    def mm(blk):
        m, k, n, sh, sw = blk
        cfg = ttnn.MinimalMatmulConfig(M_block_size=m, K_block_size=k, N_block_size=n, subblock_h=sh, subblock_w=sw,
                                       compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))
        return ttnn.experimental.minimal_matmul(xt, wt, compute_kernel_config=LP.ckc, dtype=ttnn.bfloat16, config=cfg)

    arms = []
    for blk in blocks(A.qblocks):
        if blk == "served":
            arms.append(("served", lambda: T._dit_step_mm(xt, wt, None, LP, ttnn.bfloat16, None)))
        else:
            arms.append((f"mm{blk}", lambda blk=blk: mm(blk)))
    return arms, ref, (xt, wt)


def case(rows, site):
    arms, ref, held = qkvg_arms(rows) if site == "qkvg" else gres_arms(rows, site)
    rec = {"rows": rows, "site": site, "M": A.samples, "arms": {}}
    live, first = [], None
    for lab, fn in arms:
        try:
            o = fn()
            if o is None:
                rec["arms"][lab] = {"err": "declined"}
                continue
            got = ttnn.to_torch(o)
            ttnn.deallocate(o)
            first = got if first is None else first   # the served arm: "eq" is torch.equal to it
            d = got.double() - ref
            rec["arms"][lab] = {"rel_rms": float(d.norm() / ref.norm()), "max_err": float(d.abs().max()),
                                "eq": bool(torch.equal(got, first))}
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
    for t in held:
        ttnn.deallocate(t)
    print(json.dumps({"rows": rows, "site": site, "aiclk": rec["aiclk"],
                      "ms": {k: v.get("ms", v.get("err")) for k, v in rec["arms"].items()}}), flush=True)
    return rec


with open(A.out, "a") as f:
    for rows in (int(v) for v in A.rows.split(",")):
        for site in A.sites.split(","):
            f.write(json.dumps(case(rows, site)) + "\n")
            f.flush()
