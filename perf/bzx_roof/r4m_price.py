"""bzx-trunk-roof R4m: Boltz-2 (c_z 128, BH normal + trimul_t1 + ws_l1dest) copy of perf/opendde_v2/zpass/t2g_price.py.

Price of moving the trimul's out-gate GEMM from T1 into the tail T2, before any kernel is written (opendde-v2-wc-zpass).

One TriangleMultiplication at c_z 512 called as the pairformer calls it (perf/opendde_v2/wcfuse/t1mc.py's module, mask
and weights) under opendde.BH_NORMAL_LEVERS. Arms, all timing-only bench knobs of the shipped kernels:
  base  the module as served
  nog   trimul_tail.T1_NOG = 1: no T1 launch computes, packs or writes g_out (NG 0, same launches; T2 reads stale g)
  t2x2  trimul_tail.T2_ABL = 128: T2 runs its p GEMM twice, the K x N contraction the gate GEMM would add to it
  both  nog and t2x2 together: the lever's module as far as the shipped kernels can show it
  ln    trimul_tail.T2_ABL = 1: T2 skips its LayerNorm, an upper bound on what T2_FOLD (four of its five passes) frees
  bothln  nog, T2 with two GEMMs and no LayerNorm: the lever with T2_FOLD, at FOLD's best
base - both is the lever's module gain: base - nog is what T1 gives up with g_out gone at today's launch count,
t2x2 - base what one more GEMM costs inside T2. Skipping T2's p GEMM (T2_ABL 2, price-1128c) cannot price that:
T2 is bound on its reader, so a skipped GEMM reads free whether or not a second one would be. One JSON line per N:
median and min ms of interleaved warm synchronized calls, served counters, AICLK sampled during the timed loop.

usage: TT_VISIBLE_DEVICES=<chip> timeout 900 python perf/opendde_v2/zpass/t2g_price.py --ns 256,512,1024 --out x.jsonl
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--ns", default="512")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--c", type=int, default=128)
ap.add_argument("--variants", default="start,end")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import tenstorrent as T, trimul_tail as TT, boltz2

dev = T.get_device()
T._LEVERS = frozenset(boltz2.BH_LEVERS_NORMAL | {"trimul_t1", "ws_l1dest"})
kcfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
C = A.c
g = torch.Generator().manual_seed(0)
r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5  # noqa: E731
sd = {"norm_in.weight": 1 + 0.1 * torch.randn(C, generator=g), "norm_in.bias": 0.1 * torch.randn(C, generator=g),
      "norm_out.weight": 1 + 0.1 * torch.randn(C, generator=g), "norm_out.bias": 0.1 * torch.randn(C, generator=g),
      "g_in.weight": r(2 * C, C), "p_in.weight": r(2 * C, C), "g_out.weight": r(C, C), "p_out.weight": r(C, C)}
sd = {k: v.to(torch.bfloat16).float() for k, v in sd.items()}
ARMS = [("base", 0, 0, 0), ("nog", 0, 0, 1), ("t2x2", 0, 128, 0), ("both", 0, 128, 1), ("ln", 0, 1, 0),
        ("bothln", 0, 129, 1)]   # name, T1_ABL, T2_ABL, T1_NOG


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
    return {"t2": list(TT.T2_STATS), "t1": list(TT.T1_STATS)}


def run(mod, arm, zt, m):
    TT.T1_ABL, TT.T2_ABL, TT.T1_NOG = arm[1], arm[2], arm[3]
    try:
        return mod(zt, m, add_to_input=True)
    finally:
        TT.T1_ABL = TT.T2_ABL = TT.T1_NOG = 0


emit({"arch": str(dev.arch()), "grid": tuple(T.COMPUTE_GRID_MAIN), "c": C, "arms": [a[0] for a in ARMS],
      "visible": os.environ.get("TT_VISIBLE_DEVICES")})
for n in [int(v) for v in A.ns.split(",") if v]:
    z0 = (torch.randn(1, n, n, C, generator=g) * 2.0 ** -6).to(torch.bfloat16)
    nv = n - n // 16
    v = (torch.arange(n) < nv).float()
    m = up((v[:, None] * v[None, :])[None])
    for var in A.variants.split(","):
        rec = {"n": n, "variant": var}
        try:
            mod = T.TriangleMultiplication(var == "end", sd, kcfg)
            zs, served, failed = {}, {}, {}
            for arm in ARMS:   # compile + warm; an arm that does not build is dropped, the others still time
                s0 = stats()
                try:
                    zs[arm[0]] = run(mod, arm, up(z0), m)
                    ttnn.synchronize_device(dev)
                except Exception as e:
                    failed[arm[0]] = f"{type(e).__name__}: {e}"[:300]
                    zs.pop(arm[0], None)
                    continue
                s1 = stats()
                served[arm[0]] = {k: [b - a for a, b in zip(s0[k], s1[k])] for k in s0}
            rec["served"], rec["failed"] = served, failed
            rec["t1_why"] = dict(TT.T1_WHY)
            live = [a for a in ARMS if a[0] in zs]
            ts = {a[0]: [] for a in live}
            with clocksample.during(period=0.2) as clk:
                for i in range(A.reps):
                    for arm in (live if i % 2 == 0 else live[::-1]):
                        t0 = time.perf_counter()
                        zs[arm[0]] = run(mod, arm, zs[arm[0]], m)
                        ttnn.synchronize_device(dev)
                        ts[arm[0]].append((time.perf_counter() - t0) * 1e3)
                rec["aiclk"] = clk.summary()
            for z in zs.values():
                ttnn.deallocate(z)
            rec["ms"] = {k: round(statistics.median(x), 4) for k, x in ts.items()}
            rec["ms_min"] = {k: round(min(x), 4) for k, x in ts.items()}
            b = rec["ms"]
            for k, arm, sign in (("t1_gout_ms", "nog", 1), ("t2_gemm_ms", "t2x2", -1), ("net_gain_ms", "both", 1),
                                 ("t2_ln_ms", "ln", 1), ("net_gain_fold_ms", "bothln", 1)):
                if arm in b:
                    rec[k] = round(sign * (b["base"] - b[arm]), 4)
        except Exception as e:   # one size failing must not lose the others
            rec["error"] = f"{type(e).__name__}: {e}"[:600]
        emit(rec)
    ttnn.deallocate(m)
