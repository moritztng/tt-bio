"""T1 (`trimul_in_t1`) pipe sweep at Boltz-2's trunk key (c_z 128, hidden 128, masked, bf16 weights, HiFi4 trunk
config), one call shape as the fold runs it. Every config is timed in interleaved rounds (order rotated each round),
synced, warm; its a, b, g_out are compared byte for byte with the default's. Stage-skip configs (T1_ABL) give the
per-pipe picture: DRAM pipe alone = time with compute skipped, compute pipe alone = time with DRAM skipped.

usage: TT_VISIBLE_DEVICES=<chip> python perf/bzg_pipet1/sweep.py --n 512 --rounds 8 --reps 10 --out out.jsonl
       [--only name,name]   config names below; ablations ride along unless --no-abl
"""
import argparse, hashlib, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--only", default="")
ap.add_argument("--no-abl", action="store_true")
ap.add_argument("--cfg", default="", help="extra configs 'name:K=V+K=V@gx,gy;...' (knobs as in CFG, grid optional)")
ap.add_argument("--out", default="")
ap.add_argument("--timing-lock", default="", help="flock this file around the timed rounds only (builds run outside it)")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio import mm_generic as MG
from tt_bio.af2 import compute_kernel_config
import clocksample

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
g0 = tuple(T.COMPUTE_GRID_MAIN)
full = dev.compute_with_storage_grid_size()
TT.set_t1(True)
n, C, h = A.n, 128, 128

# name -> (knobs, grid). Knobs are trimul_tail module attributes; every one of them is in T1's program-cache key.
CFG = {"base": ({}, g0)}
CFG.update({f"rb{v}": ({"T1_RB": v}, g0) for v in (4, 16)})
CFG.update({f"zpre{v}": ({"T1_ZPRE": v}, g0) for v in (3, 4)})
CFG.update({f"nb{v}": ({"T1_NB": v}, g0) for v in (4, 8, 16)})
CFG.update({f"rows{v}": ({"T1_ROWS": v}, g0) for v in (8, 16, 32)})
CFG.update({"sbw2": ({"T1_SBW": 2}, g0), "lnblk2": ({"T1_LN_BLK": 2}, g0), "lnblk4": ({"T1_LN_BLK": 4}, g0),
            "wfl": ({"T1_WFL": 1}, g0), "mcast0": ({"T1_MCAST": 0}, g0),
            "split": ({"T1_SPLIT": 1}, g0), "split_nb4": ({"T1_SPLIT": 1, "T1_NB": 4}, g0),
            "split_nb8": ({"T1_SPLIT": 1, "T1_NB": 8}, g0), "split_zpre3": ({"T1_SPLIT": 1, "T1_ZPRE": 3}, g0),
            "split_mc2": ({"T1_SPLIT": 1, "T1_MCAST": 2}, g0),
            "nb8_rb16": ({"T1_NB": 8, "T1_RB": 16}, g0), "rows8_nb8": ({"T1_ROWS": 8, "T1_NB": 8}, g0)})
for gx in range(2, full.x + 1):
    if (gx, g0[1]) != g0 and gx >= g0[0] - 2:
        CFG[f"grid{gx}x{g0[1]}"] = ({}, (gx, g0[1]))
if (full.x, full.y) != g0:
    CFG[f"grid{full.x}x{full.y}"] = ({}, (full.x, full.y))
for spec in [v for v in A.cfg.split(";") if v]:
    nm, rest = spec.split(":")
    kvs, _, gs = rest.partition("@")
    CFG[nm] = ({k: int(v) for k, v in (e.split("=") for e in kvs.split("+") if e)},
               tuple(int(v) for v in gs.split(",")) if gs else g0)
if A.only:
    keep = set(A.only.split(",")) | {"base"} | {v.split(":")[0] for v in A.cfg.split(";") if v}
    CFG = {k: v for k, v in CFG.items() if k in keep}
if not A.no_abl:   # 1 LN, 2 g_out mm, 4 [a|b] mm, 8 gate | 16 z reads, 32 gather, 64 writes
    CFG.update({f"abl{m}": ({"T1_ABL": m}, g0) for m in (112, 15, 127, 16, 32, 64, 1, 6)})

gen = torch.Generator().manual_seed(0)
up = lambda t: ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
g_in, p_in = torch.randn(2 * h, C, generator=gen) / C ** 0.5, torch.randn(2 * h, C, generator=gen) / C ** 0.5
g_out = torch.randn(C, C, generator=gen) / C ** 0.5
gamma, beta = 1 + 0.1 * torch.randn(C, generator=gen), 0.1 * torch.randn(C, generator=gen)
wpT, wgT, wgo = TT.t1_host_weights(g_in.to(torch.bfloat16).t(), p_in.to(torch.bfloat16).t(),
                                   g_out.to(torch.bfloat16).t())
W = [up(t) for t in (gamma, beta, wpT, wgT, wgo)]
z = (torch.randn(1, n, n, C, generator=gen) * 2 + torch.randn(1, n, n, 1, generator=gen)).to(torch.bfloat16)
m = (torch.rand(1, n, n, generator=gen) > 0.1).to(torch.bfloat16)
dz, dm = up(z), up(m)


TT.T1_GRID_TRIM = False   # configs name their grid; t1_grid has its own config below


def call(grid):
    return TT.fused_in_ln(dz, *W, ckc, grid, mask=dm)


def free(ts):
    for t in ts or []:
        if t is not None and t.is_allocated():
            ttnn.deallocate(t)


class knobs:
    def __init__(self, kv):
        self.kv = kv

    def __enter__(self):
        self.prev = {k: getattr(TT, k) for k in self.kv}
        for k, v in self.kv.items():
            setattr(TT, k, v)

    def __exit__(self, *a):
        for k, v in self.prev.items():
            setattr(TT, k, v)


def digest(outs):
    hs = hashlib.sha256()
    for o in outs:
        hs.update(ttnn.to_torch(o).contiguous().view(torch.int16).numpy().tobytes())
    return hs.hexdigest()[:16]


def once(kv, grid, reps):
    """Per-call ms of `reps` back-to-back calls and one sync: host dispatch overlaps the device, so this reads the
    device time wherever the device is the slower side (T1 in a fold is), not device + dispatch."""
    with knobs(kv):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(reps):
            free(call(grid))
        ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e3 / reps


info = {"n": n, "grid_main": g0, "grid_full": [full.x, full.y], "t1_plan": TT.t1_plan((4, 8, 4), False),
        "il": TT.t1_rows(TT.t1_plan((4, 8, 4), False)[1], (n // 32) ** 2, g0[0] * g0[1]),
        "nb_split": TT.t1_dm((4, 8, 4), True, False), "timing": "pipelined, one sync per reps", "configs": list(CFG)}
print(json.dumps(info), flush=True)
res, alive = {}, []
for name, (kv, grid) in CFG.items():   # build + bit-equality, warm
    with knobs(kv):
        outs = call(grid)
        if outs is None:
            res[name] = {"declined": TT.t1_eligible(dz, *W, dm)}
            continue
        ttnn.synchronize_device(dev)
        res[name] = {"digest": digest(outs), "knobs": kv, "grid": grid}
        free(outs)
    alive.append(name)
    print(name, res[name], flush=True)
base_dig = res["base"]["digest"]
for k in alive:
    res[k]["equal"] = res[k]["digest"] == base_dig
    res[k]["ms"] = []
if A.timing_lock:
    import fcntl, os
    lk = open(A.timing_lock, "a")
    tw = time.time()
    fcntl.flock(lk, fcntl.LOCK_EX)
    print(f"timing lock after {time.time() - tw:.0f}s, loadavg {os.getloadavg()}", flush=True)
for k in alive:   # re-warm after the wait
    once(*CFG[k], 2)
clk = clocksample.during(period=0.5).__enter__()
t0 = time.time()
for r in range(A.rounds):
    order = alive[r % len(alive):] + alive[:r % len(alive)]
    for k in order:
        kv, grid = CFG[k]
        res[k]["ms"].append(round(once(kv, grid, A.reps), 4))
    print(f"round {r} {time.time() - t0:.0f}s base {res['base']['ms'][-1]}", flush=True)
clk.__exit__(None, None, None)
for k in alive:
    v = res[k]["ms"]
    res[k]["med"], res[k]["min"] = round(statistics.median(v), 4), min(v)
import os
out = {"info": info, "aiclk": clk.summary(), "loadavg_end": os.getloadavg(), "res": res}
b = res["base"]["med"]
for k in alive:
    print(f"{k:14s} med {res[k]['med']:.4f} min {res[k]['min']:.4f} d {res[k]['med'] - b:+.4f} eq {res[k]['equal']}")
print(json.dumps({"aiclk": out["aiclk"]}))
if A.out:
    Path(A.out).write_text(json.dumps(out) + "\n")
