#!/usr/bin/env python3
"""SDPA-ZONE harness: the token DiT's attention as the page cell runs it (Boltz-2 BH normal, one sample, 512 tokens,
16 heads in 64-lane padded heads read out of the fused [1, 512, 3072] qkv in L1, [1, 16, 512, 512] bfloat8_b pair
bias in DRAM, HiFi4, bf16 out to L1), one `_sdpa32_fused` call. Synced wall over K calls between syncs, AICLK
sampled during; with --digest, a sha of the output so a kernel change can be checked bit-exact against base."""
import argparse, hashlib, json, statistics as st, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import tenstorrent as T
from tt_bio import boltz2


def inputs(dev, heads=16, dh=48, lanes=64, n=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    qkv = torch.zeros(1, n, 3, heads, lanes)
    qkv[..., :dh] = torch.randn(1, n, 3, heads, dh, generator=g)
    qkv = qkv.reshape(1, n, 3 * heads * lanes)
    z = torch.randn(1, heads, n, n, generator=g) * 2
    tq = ttnn.from_torch(qkv, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    tz = ttnn.from_torch(z, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    return tq, tz


def call(tq, tz, heads=16, dh=48):
    return T._sdpa32_fused(ttnn.unsqueeze(tq, 1), tz, dh ** -0.5, heads, out_dtype=ttnn.bfloat16, ckc=T._SDPA32_CKC,
                           memory_config=ttnn.L1_MEMORY_CONFIG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace", action="store_true", help="time a captured trace of K calls per arm (device time)")
    ap.add_argument("--arms", default="base", help="comma list; each arm is + joined levers added to BH normal")
    a = ap.parse_args()
    base = frozenset(boltz2.BH_LEVERS_NORMAL)
    arms = {name: base | frozenset(x for x in name.split("+") if x and x != "base" and not x.startswith("qc"))
            for name in a.arms.split(",")}
    # "qcN" in an arm: force a q chunk of N rows (k chunk and grid as served), a probe of the core split only.
    orig = T._sdpa32_chunks

    def forced(dev, B, heads, n):
        qc = getattr(forced, "qc", None)
        out = orig(dev, B, heads, n)
        return (qc, out[1], out[2], None) if qc else out
    T._sdpa32_chunks = forced

    def use(name):
        T._LEVERS = arms[name]
        forced.qc = next((int(x[2:]) for x in name.split("+") if x.startswith("qc")), None)
    dev = ttnn.open_device(device_id=0, **({"trace_region_size": 64 << 20} if a.trace else {}))
    res = {"arms": {}, "trace": a.trace}
    try:
        tq, tz = inputs(dev)
        for name, lv in arms.items():
            use(name)
            o = call(tq, tz)
            chunks = T._sdpa32_chunks(dev, 1, 16, 512)
            res["arms"][name] = {"digest": hashlib.sha256(ttnn.to_torch(o).view(torch.int16).numpy().tobytes()).hexdigest()[:16],
                                 "chunks": [chunks[0], chunks[1], str(chunks[2]), len(chunks[3]) if chunks[3] else None],
                                 "t": []}
            ttnn.deallocate(o)
            for _ in range(3):
                ttnn.deallocate(call(tq, tz))
        tids = {}
        if a.trace:
            for name, lv in arms.items():
                use(name)
                ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                outs = [call(tq, tz) for _ in range(a.k)]
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                tids[name] = (tid, outs)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        with clocksample.during(period=0.1) as clk:
            for _ in range(a.reps):
                if a.trace:
                    for name, (tid, _) in tids.items():
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                        ttnn.synchronize_device(dev)
                        res["arms"][name]["t"].append((time.perf_counter() - t0) / a.k)
                    continue
                for name, lv in arms.items():
                    use(name)
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    outs = [call(tq, tz) for _ in range(a.k)]
                    ttnn.synchronize_device(dev)
                    res["arms"][name]["t"].append((time.perf_counter() - t0) / a.k)
                    for o in outs:
                        ttnn.deallocate(o)
        for name, r in res["arms"].items():
            t = r.pop("t")
            r.update(us=round(1e6 * st.median(t), 2), us_min=round(1e6 * min(t), 2))
            print(name, r, flush=True)
        res["aiclk"] = clk.summary()
        print(res["aiclk"], flush=True)
    finally:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
