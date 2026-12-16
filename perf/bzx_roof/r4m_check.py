"""bzx-trunk-roof R4m check: `trimul_t2gz` (T1 writes no g_out, T2 computes the gate from z) against the same module
without it, both against a float64 torch reference, and timed interleaved in one loop.

One Boltz-2 TriangleMultiplication (c_z 128) under boltz2.BH_LEVERS_NORMAL + trimul_t1 + ws_l1dest, start and end,
called as the pairformer calls it (pair mask, residual folded: add_to_input=True). Per arm: rel rms and max abs of
the update (out - z) against float64, served counters (T1, T2, TRIMUL_GZ_STATS), median / min ms of synchronized
warm calls, AICLK sampled during the timed loop. One JSON line per (n, variant).

usage: TT_VISIBLE_DEVICES=<chip> timeout 900 python perf/bzx_roof/r4m_check.py --out x.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--ns", default="512")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--variants", default="start,end")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import tenstorrent as T, trimul_tail as TT, boltz2

dev = T.get_device()
BASE = frozenset(boltz2.BH_LEVERS_NORMAL | {"trimul_t1", "ws_l1dest"})
ARMS = [("off", BASE), ("gz", BASE | {"trimul_t2gz"})]
kcfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
C = 128
g = torch.Generator().manual_seed(0)
r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5  # noqa: E731
sd = {"norm_in.weight": 1 + 0.1 * torch.randn(C, generator=g), "norm_in.bias": 0.1 * torch.randn(C, generator=g),
      "norm_out.weight": 1 + 0.1 * torch.randn(C, generator=g), "norm_out.bias": 0.1 * torch.randn(C, generator=g),
      "g_in.weight": r(2 * C, C), "p_in.weight": r(2 * C, C), "g_out.weight": r(C, C), "p_out.weight": r(C, C)}
sd = {k: v.to(torch.bfloat16).float() for k, v in sd.items()}


def ref_f64(z, mask, incoming):
    """Boltz-2 TriangleMultiplication{Outgoing,Incoming} update in float64 (reference.py casts a, b to float32)."""
    W = {k: v.double() for k, v in sd.items()}
    ln = lambda x, p: torch.nn.functional.layer_norm(x, (C,), W[p + ".weight"], W[p + ".bias"], 1e-5)  # noqa: E731
    x = ln(z, "norm_in")
    x_in = x
    x = (x @ W["p_in.weight"].T) * torch.sigmoid(x @ W["g_in.weight"].T) * mask.unsqueeze(-1)
    a, b = x.chunk(2, dim=-1)
    x = torch.einsum("bkid,bkjd->bijd" if incoming else "bikd,bjkd->bijd", a, b)
    return (ln(x, "norm_out") @ W["p_out.weight"].T) * torch.sigmoid(x_in @ W["g_out.weight"].T)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def up(t):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def stats():
    return {"t1": list(TT.T1_STATS), "t2": list(TT.T2_STATS), "gz": list(T.TRIMUL_GZ_STATS)}


def run(mod, levers, zt, m):
    T._LEVERS = levers
    return mod(zt, m, add_to_input=True)


emit({"arch": str(dev.arch()), "grid": tuple(T.COMPUTE_GRID_MAIN), "c": C, "arms": [a[0] for a in ARMS]})
for n in [int(v) for v in A.ns.split(",") if v]:
    z0 = (0.25 * torch.randn(1, n, n, C, generator=g)).to(torch.bfloat16)
    nv = n - n // 16
    v = (torch.arange(n) < nv).float()
    mt = (v[:, None] * v[None, :])[None]
    m = up(mt)
    for var in A.variants.split(","):
        rec = {"n": n, "variant": var}
        try:
            ref = ref_f64(z0.double(), mt.double(), var == "end")
            mod = T.TriangleMultiplication(var == "end", sd, kcfg)
            zs, served, acc = {}, {}, {}
            for name, lv in ARMS:   # compile + first call, checked against float64
                s0 = stats()
                out = run(mod, lv, up(z0), m)
                ttnn.synchronize_device(dev)
                s1 = stats()
                served[name] = {k: [b - a for a, b in zip(s0[k], s1[k])] for k in s0}
                upd = ttnn.to_torch(out).double().reshape(ref.shape) - z0.double()
                d = upd - ref
                acc[name] = {"rel_rms": float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()),
                             "max_abs": float(d.abs().max())}
                zs[name] = out
            rec["served"], rec["acc_f64"] = served, acc
            ts = {a[0]: [] for a in ARMS}
            with clocksample.during(period=0.2) as clk:
                for i in range(A.reps):
                    for name, lv in (ARMS if i % 2 == 0 else ARMS[::-1]):
                        t0 = time.perf_counter()
                        zs[name] = run(mod, lv, zs[name], m)
                        ttnn.synchronize_device(dev)
                        ts[name].append((time.perf_counter() - t0) * 1e3)
                rec["aiclk"] = clk.summary()
            for z in zs.values():
                ttnn.deallocate(z)
            rec["ms"] = {k: round(statistics.median(x), 4) for k, x in ts.items()}
            rec["ms_min"] = {k: round(min(x), 4) for k, x in ts.items()}
            rec["gz_minus_off_ms"] = round(rec["ms"]["gz"] - rec["ms"]["off"], 4)
            rec["rejects"] = {"|".join(k): v for k, v in TT.REJECTS.items() if "gz" in k[0] or k[0].startswith("t2:")}
        except Exception as e:   # one variant failing must not lose the others
            import traceback
            rec["error"] = f"{type(e).__name__}: {e}"[:600]
            rec["tb"] = traceback.format_exc()[-1500:]
        emit(rec)
    ttnn.deallocate(m)
