#!/usr/bin/env python3
"""The fused pair recycle (tt_bio.pair_recycle) against the three programs it replaces, timed and graded.

Both arms compute init + rms_norm(z, g) @ W for pair tensors [1, n, n, C] as the RFD4 trunk's `_recycle` does:
composed = rms_norm, `_pair_proj_minimal_matmul` (or linear), `rne_add`; fused = one program. Each is timed warm
and synced, arms interleaved, with the AICLK sampled during, and graded against float64 on the values the card holds:
rel RMS of the update (out - init) and the share of elements equal to the float64 sum rounded to bfloat16.

    python perf/rfd4/e2e/recycle_fused.py --n 352 --c 384 --rounds 5 --reps 10 --out rec.jsonl
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--c", type=int, default=384)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--mu", type=float, default=3.0, help="per-(i, j) offset of z in std units, as real pair rows have")
ap.add_argument("--z8", action="store_true", help="the bfloat8_b pair stream (`pair_bfp8z`): z, init and the sum "
                                                  "bfp8, against rms_norm, the projection and ttnn.add(dtype=bfp8)")
ap.add_argument("--probe", action="store_true", help="no timing: the fused program at every mix of bf16 / bfp8 for z, "
                                                     "init and the output, each against float64 (which format breaks)")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, pair_recycle as PR, rne_add
from tt_bio.rfd4 import trunk as TR
import clocksample

dev = T.get_device()
ckc = TR.compute_kernel_config()
gen = torch.Generator().manual_seed(0)
n, c = A.n, A.c
put = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
zdt = ttnn.bfloat8_b if A.z8 else ttnn.bfloat16
putz = lambda t: ttnn.from_torch(t, dtype=zdt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
z = putz(torch.randn(1, n, n, c, generator=gen) + A.mu * torch.randn(1, n, n, 1, generator=gen))
init = putz(torch.randn(1, n, n, c, generator=gen))
g_h = 1 + 0.2 * torch.randn(c, generator=gen)
w_h = torch.randn(c, c, generator=gen) / c ** 0.5          # torch layout [out, in]
g_t, w_t = put(g_h), put(w_h.t().contiguous())
g_h, w_h = ttnn.to_torch(g_t).double().reshape(c), ttnn.to_torch(w_t).double().reshape(c, c).t()  # as the card holds them
wf = PR.weight(g_h, w_h, dev)
assert A.z8 or A.probe or PR.eligible(z, init, wf), "pair_recycle declined"


def composed():
    h = ttnn.rms_norm(z, weight=g_t, epsilon=TR.EPS, compute_kernel_config=ckc)
    if h.dtype != ttnn.bfloat16:
        h8, h = h, ttnn.typecast(h, ttnn.bfloat16)
        ttnn.deallocate(h8)
    p = T._pair_proj_minimal_matmul(h, w_t, ckc, ttnn.bfloat16)
    if p is None:
        p = ttnn.linear(h, w_t, dtype=ttnn.bfloat16, compute_kernel_config=ckc)
    ttnn.deallocate(h)
    out = ttnn.add(init, p, dtype=zdt) if A.z8 else rne_add.rne_add(init, p)   # Trunk._recycle's two arms
    ttnn.deallocate(p)
    return out


def fused():
    return PR.pair_recycle(z, init, wf, TR.EPS)


def timed(f):
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        o = f()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(o)
    return ms


if A.probe:
    rec = {"n": n, "c": c, "probe": {}}
    zt = torch.randn(1, n, n, c, generator=gen) + A.mu * torch.randn(1, n, n, 1, generator=gen)
    it = torch.randn(1, n, n, c, generator=gen)
    dts = {"16": ttnn.bfloat16, "8": ttnn.bfloat8_b}
    for fz in dts:
        for fi in dts:
            zz = ttnn.from_torch(zt, dtype=dts[fz], layout=ttnn.TILE_LAYOUT, device=dev)
            ii = ttnn.from_torch(it, dtype=dts[fi], layout=ttnn.TILE_LAYOUT, device=dev)
            zh, ih = ttnn.to_torch(zz).double(), ttnn.to_torch(ii).double()
            u = (zh * (zh.pow(2).mean(-1, keepdim=True) + TR.EPS).rsqrt() * g_h) @ w_h.t()
            for fo in dts:
                o = PR.pair_recycle(zz, ii, wf, TR.EPS, out_dtype=dts[fo])
                oh = ttnn.to_torch(o).double()
                ttnn.deallocate(o)
                rec["probe"][f"z{fz}_i{fi}_o{fo}"] = [float(((oh - ih - u).pow(2).mean() / u.pow(2).mean()).sqrt()),
                                                      bool(torch.isfinite(oh).all())]
            if fz == "8" and fi == "16":   # is it the fidelity's phases on a bfp8 srcA
                for fid in ("HiFi3", "HiFi2", "LoFi"):
                    o = PR.pair_recycle(zz, ii, wf, TR.EPS, fidelity=getattr(ttnn.MathFidelity, fid))
                    oh = ttnn.to_torch(o).double()
                    ttnn.deallocate(o)
                    rec["probe"][f"z8_i16_o8_{fid}"] = [float(((oh - ih - u).pow(2).mean() / u.pow(2).mean()).sqrt()),
                                                         bool(torch.isfinite(oh).all()),
                                                         float(torch.isfinite(oh).double().mean())]
            ttnn.deallocate(zz)
            ttnn.deallocate(ii)
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as fh:
            fh.write(line + "\n")
    sys.exit(0)
zd, idd = ttnn.to_torch(z).double(), ttnn.to_torch(init).double()
upd = (zd * (zd.pow(2).mean(-1, keepdim=True) + TR.EPS).rsqrt() * g_h) @ w_h.t()
ref = idd + upd
ref16 = ref.float().to(torch.bfloat16).double()   # torch rounds to nearest even
rec = {"n": n, "c": c, "stream": "bfp8" if A.z8 else "bf16", "mb_composed": round(7 * n * n * c * 2 / 1e6, 1), "mb_fused": round(3 * n * n * c * 2 / 1e6, 1)}
for name, f in (("composed", composed), ("fused", fused)):
    o = f()   # compile
    od = ttnn.to_torch(o).double()
    ttnn.deallocate(o)
    rec[f"{name}_update_rel_rms"] = float(((od - ref).pow(2).mean() / upd.pow(2).mean()).sqrt())
    rec[f"{name}_equal_rne_float64"] = float((od == ref16).double().mean())
    rec[f"{name}_finite"] = bool(torch.isfinite(od).all())
ms = {"composed": [], "fused": []}
load0 = os.getloadavg()[0]
with clocksample.during(period=0.5) as clk:
    for _ in range(A.rounds):
        for name, f in (("composed", composed), ("fused", fused)):
            ms[name] += timed(f)
summ = clk.summary()
for name, v in ms.items():
    rec[f"{name}_ms"] = round(statistics.median(v), 4)
    rec[f"{name}_ms_min_max"] = [round(min(v), 4), round(max(v), 4)]
rec["saved_ms"] = round(rec["composed_ms"] - rec["fused_ms"], 4)
rec["saved_s_a_design"] = round(rec["saved_ms"] * 120e-3, 3)   # 120 recycled passes a design
rec["GBps_fused"] = round(rec["mb_fused"] / rec["fused_ms"], 1)
rec.update(aiclk=summ, load1=round(load0, 2), load1_end=round(os.getloadavg()[0], 2), nproc=os.cpu_count(),
           card=os.environ.get("TT_VISIBLE_DEVICES"), t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
line = json.dumps(rec)
print(line, flush=True)
if A.out:
    with open(A.out, "a") as fh:
        fh.write(line + "\n")
