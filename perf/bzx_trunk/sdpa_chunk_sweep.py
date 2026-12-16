#!/usr/bin/env python3
"""TF5: sweep the triangle-attention SDPA (q_chunk, k_chunk) grid at the page cell.

The fold picks its pair from a ladder (`_tri_att_q_chunks` / `_tri_att_k_chunks`), widest first,
and takes the first rung that RUNS. That makes "the ladder is optimal" an assumption, not a
measurement: no harness has timed the rungs it skips at this exact shape. This does.

Arm 0 records the pick under Boltz-2 Blackhole normal plus any TT_BIO_LEVERS edits.
Every other arm is a forced (q_chunk, k_chunk). Arms interleave per rep so
host or clock drift hits them all, and each arm's output is compared to arm 0's on host, since
k_chunk sets the online-softmax reduction order and a faster rung that moves numerics is a graded
lever, not a free one.
"""
import argparse, importlib.metadata as im, json, os, statistics as st, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import torch
import ttnn
from tt_bio.boltz2 import BH_LEVERS_NORMAL
from tt_bio import tenstorrent as T
from tt_bio import triatt_sdpa as TS
from perf import clocksample as CS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=32)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--out", default="perf/bzx_trunk/out/sdpa_chunk_sweep.json")
    a = ap.parse_args()
    # A bare kernel call misses the model's triatt_k1 and prices an already shipped win.
    active = T.model_levers(normal=BH_LEVERS_NORMAL)
    with T.lever_scope(active):
        sweep(a, active)


def sweep(a, active):
    S, H, D = a.n, a.heads, a.head_dim
    scale = D ** -0.5

    dev = T.get_device()
    if T.is_wormhole():
        raise ValueError("This sweep uses the Blackhole Boltz-2 defaults")
    torch.manual_seed(0)
    f = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
    q = f(torch.randn(S, H, S, D) * 0.5)
    k = f(torch.randn(S, H, S, D) * 0.5)
    v = f(torch.randn(S, H, S, D) * 0.5)
    b = f(torch.randn(1, H, S, S) * 2.0)

    # what the production ladder serves here
    T.SDPA_CHUNK_PICKS.clear()
    o0 = T._tri_att_sdpa_at(q, k, v, b, scale)
    served = dict(T.SDPA_CHUNK_PICKS).get((S, S))
    ref = ttnn.to_torch(o0).float()
    ttnn.deallocate(o0)
    assert served, "the ladder recorded no pick"
    sq, sk, sroute = served

    ladder = {"q_chunks": list(T._tri_att_q_chunks(S, S)),
              "k_chunks": list(T._tri_att_k_chunks(S, S, H, D, ttnn.bfloat16))}

    cands = [c for c in range(32, S + 1, 32) if S % c == 0]
    arms, declined = {}, {}

    def probe(qc, kc):
        try:
            o = TS.sdpa(q, k, v, b, scale, qc, kc)
        except Exception as exc:  # noqa: BLE001
            return None, f"raise:{type(exc).__name__}"
        if o is None:
            return None, "fused_declined"
        return o, "fused"

    for qc in cands:
        for kc in cands:
            o, why = probe(qc, kc)
            if o is None:
                declined[f"{qc}x{kc}"] = why
                continue
            t = ttnn.to_torch(o).float()
            ttnn.deallocate(o)
            d = (t - ref)
            arms[f"{qc}x{kc}"] = {"q_chunk": qc, "k_chunk": kc, "route": why,
                                  "max_abs_vs_served": float(d.abs().max()),
                                  "rel_rms_vs_served": float(d.pow(2).mean().sqrt()
                                                             / ref.pow(2).mean().sqrt())}

    def timed(qc, kc):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        o = TS.sdpa(q, k, v, b, scale, qc, kc)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) * 1e3
        if o is not None:
            ttnn.deallocate(o)
        return dt

    def timed_served():
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        o = T._tri_att_sdpa_at(q, k, v, b, scale)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) * 1e3
        ttnn.deallocate(o)
        return dt

    order = ["served"] + sorted(arms, key=lambda s: arms[s]["q_chunk"] * 10000 + arms[s]["k_chunk"])
    times = {n: [] for n in order}
    stop, clk, load = threading.Event(), {}, []
    th = threading.Thread(target=CS.sample_aiclk, args=(stop, clk),
                          kwargs={"period": 1.0, "load": load}, daemon=True)
    th.start()
    try:
        for r in range(a.warm + a.reps):
            for n in order:
                dt = timed_served() if n == "served" else timed(arms[n]["q_chunk"], arms[n]["k_chunk"])
                if r >= a.warm:
                    times[n].append(dt)
    finally:
        stop.set(); th.join(timeout=5)

    samples = clk.get(0, [])
    med = {n: st.median(times[n]) for n in order}
    base = med["served"]
    for n in order:
        if n in arms:
            arms[n]["median_ms"] = med[n]
            arms[n]["vs_served"] = med[n] / base
    res = {"n": S, "heads": H, "head_dim": D, "reps": a.reps, "warm": a.warm,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "grid": list(T.COMPUTE_GRID_MAIN), "ttnn": im.version("ttnn"),
           "levers": os.environ.get("TT_BIO_LEVERS", ""), "active_levers": sorted(active),
           "served": {"q_chunk": sq, "k_chunk": sk, "route": sroute, "median_ms": base},
           "ladder": ladder, "declined": declined, "arms": arms,
           "all_ms": times, "loadavg": os.getloadavg(),
           "aiclk": {"median": st.median(samples) if samples else None,
                     "min": min(samples) if samples else None,
                     "max": max(samples) if samples else None, "n": len(samples)}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("served q%d k%d %s %.3f ms  aiclk %s" % (sq, sk, sroute, base, res["aiclk"]), flush=True)
    for n in order:
        if n in arms:
            A = arms[n]
            print("  q%4d k%4d %7.3f ms  %.4fx  relrms %.2e"
                  % (A["q_chunk"], A["k_chunk"], A["median_ms"], A["vs_served"],
                     A["rel_rms_vs_served"]), flush=True)
    print("declined:", json.dumps(declined), flush=True)


if __name__ == "__main__":
    main()
