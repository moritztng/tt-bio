#!/usr/bin/env python3
"""What RFD4's trunk hands the triangle contraction, and what the call costs there against the same call alone.

Builds the trunk as `perf/rfd4/spdm/opcensus.py` does, warms it, then runs one depth-3 call with `bmm_res.matmul`
wrapped. Per contraction call it records the operands (shape, dtype, buffer, address), the keywords and three times,
each between two syncs: the call as the trunk makes it, `--reps` more on the same live operands, and (after the
trunk call, once per distinct signature) `--reps` on fresh random tensors of the same shapes and formats. Trunk time
over live repeat is what the call's place in the trunk costs; live over fresh is what these operands cost.

    TT_VISIBLE_DEVICES=<chip> python perf/rfd4/whbytes/bres_trunk.py --weights <rfd4 bundle> --batch 1 --out t.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--real", type=int, default=336)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--pair-any", action="store_true",
                help="T1 writes a and b as bfp8 even where pairing 8-row items raises the busiest core's count")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, bmm_res as B, trimul_tail as TT1
from tt_bio.rfd4 import network as N, trunk as TR
import clocksample

if A.pair_any:
    TT1.t1_pair_free = lambda nu, ncores: True
dev = T.get_device(trace=None)
state, config = N.load_checkpoint(A.weights)
cfg = config["nn"]
trunk = TR.Trunk(T.WeightScope({k: v.float() for k, v in N._sub(state, "nn.").items()}), TR.compute_kernel_config(),
                 nlayers=cfg["nlayers"], n_heads=cfg["nheads"], every_n=cfg["update_pair_repr_every_n"],
                 residual_dtype=ttnn.float32)
n, b = A.n, A.batch
g = torch.Generator().manual_seed(0)
up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
mask = torch.ones(b, n)
mask[:, A.real:] = 0
masks = TR.trunk_masks(mask, dev, residual_dtype=ttnn.float32)
s = up(torch.randn(b, n, cfg["token_dim"], generator=g), ttnn.float32)
z = up(torch.randn(b, n, n, cfg["pair_repr_dim"], generator=g), trunk.pair_dtype(masks))
conds = [up(torch.randn(b, n, cfg["dim_cond"], generator=g), ttnn.bfloat16) for _ in range(A.depth)]
call = lambda: trunk(s, z, conds, masks)  # noqa: E731


def sync_ms(f):
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    y = f()
    ttnn.synchronize_device(dev)
    return 1e3 * (time.perf_counter() - t), y


def repeat(f):
    ms = []
    for _ in range(A.reps):
        t, y = sync_ms(f)
        ms.append(t)
        ttnn.deallocate(y)
    return round(statistics.median(ms), 4)


def desc(t):
    return {"shape": [int(d) for d in t.shape], "dtype": str(t.dtype).split(".")[-1],
            "buffer": str(t.memory_config().buffer_type).split(".")[-1], "addr": int(t.buffer_address())}


orig, rows, on = B.matmul, [], [False]


def probe(a, b_, **kw):
    if not on[0]:
        return orig(a, b_, **kw)
    ms, y = sync_ms(lambda: orig(a, b_, **kw))
    if y is None:
        rows.append({"declined": True, "a": desc(a), "b": desc(b_)})
        return y
    ckc = kw.get("compute_kernel_config")
    rows.append({"trunk_ms": round(ms, 4), "live_ms": repeat(lambda: orig(a, b_, **kw)), "a": desc(a), "b": desc(b_),
                 "x": desc(y), "ta": bool(kw.get("transpose_a")), "tb": bool(kw.get("transpose_b")),
                 "fid": str(ckc.math_fidelity).split(".")[-1], "b8": bool(kw.get("b8")),
                 "rot": bool(B.rot_pays(dev, int(y.shape[-1])))})
    rows[-1]["_kw"] = {k: v for k, v in kw.items() if k != "rot"}
    return y


t1_orig, t1_ms = TT1.fused_in_ln, []


def t1_probe(*a, **kw):
    if not on[0]:
        return t1_orig(*a, **kw)
    ms, y = sync_ms(lambda: t1_orig(*a, **kw))
    if y is not None:
        t1_ms.append(ms)
    return y


B.matmul, TT1.fused_in_ln = probe, t1_probe
for _ in range(2):
    call()
untimed = statistics.median(sync_ms(call)[0] for _ in range(5))
with clocksample.during(period=0.5) as clk:
    on[0] = True
    call()
    on[0] = False
    fresh = {}
    for r in rows:
        if r.get("declined"):
            continue
        kw = r.pop("_kw")
        key = json.dumps([r["a"]["shape"], r["a"]["dtype"], r["b"]["dtype"], r["x"]["dtype"], r["ta"], r["tb"], r["fid"]])
        if key not in fresh:
            mk = lambda d: ttnn.from_torch(torch.randn(*d["shape"], generator=g), layout=ttnn.TILE_LAYOUT, device=dev,  # noqa: E731
                                           dtype=getattr(ttnn, d["dtype"].lower()), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            fa, fb = mk(r["a"]), mk(r["b"])
            fresh[key] = repeat(lambda: orig(fa, fb, **kw))
            ttnn.deallocate(fa), ttnn.deallocate(fb)
        r["fresh_ms"] = fresh[key]
done = [r for r in rows if not r.get("declined")]
med = lambda k: round(statistics.median(r[k] for r in done), 4) if done else None  # noqa: E731
out = {"cell": "bres_trunk", "n": n, "real": A.real, "batch": b, "calls": len(rows), "declined": len(rows) - len(done),
       "call_ms_untimed": round(untimed, 3), "trunk_ms": med("trunk_ms"), "live_ms": med("live_ms"),
       "fresh_ms": med("fresh_ms"), "pair_any": A.pair_any, "t1_calls": len(t1_ms),
       "t1_ms": round(statistics.median(t1_ms), 4) if t1_ms else None, "trunk_sum_ms": round(sum(r["trunk_ms"] for r in done), 3),
       "levers": sorted(getattr(trunk, "_levers", ())), "aiclk": clk.summary(), "rows": rows}
line = json.dumps(out)
print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "levers")}), flush=True)
for r in rows[:4]:
    print(json.dumps(r), flush=True)
if A.out:
    with open(A.out, "a") as f:
        f.write(line + "\n")
