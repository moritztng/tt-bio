"""The token DiT's `_sdpa32_fused` at OpenDDE v2's served shapes, served config against knob arms.

Shapes: 5 samples, 16 heads of 48 lanes padded to 64, qkv [5, 1, N, 3072] bf16 as served (dit_qkv16) at N = 2048 (1924 tokens, BH 1024) and
512 (462 tokens, BH 256); the mask is the finish_bias form, [1, 16, N, N] fp32 already divided by scale, keys past the
real tokens at `_SDPA32_PAD_MASK`, pad query rows 0. V carries the recentre's ones lane. Each arm: ms a call (one
sync over n calls) with AICLK sampled during, and rel_rms / max_abs against a float64 attention on the real rows,
beside the served arm's. Time only, no profiler. Usage (p300: TT_VISIBLE_DEVICES=<card>):
    python sdpa_probe.py OUT.jsonl [N ...]
"""
import json
import os
import sys
import time

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import clocksample  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio import sdpa_generic as SG  # noqa: E402

H, P, D, B = 16, 64, 48, 5
REAL = {2048: 1924, 512: 462, 1024: 926}
dev = T.get_device()
out_f = open(sys.argv[1], "a")
sizes = [int(a) for a in sys.argv[2:]] or [512, 2048]
only = os.environ.get("ARMS", "").split(",") if os.environ.get("ARMS") else None
F = ttnn.MathFidelity


def inputs(N, qdt):
    g = torch.Generator().manual_seed(N)
    n = REAL[N]
    qkv = torch.zeros(B, 1, N, 3 * H * P)
    for part, s in ((0, 0.35), (1, 0.35), (2, 1.0)):
        x = torch.randn(B, 1, n, H, P, generator=g) * s
        x[..., D:] = 0.0
        if part == 2:
            x[..., D] = 1.0
        qkv[:, :, :n, part * H * P:(part + 1) * H * P] = x.reshape(B, 1, n, H * P)
    scale = D ** -0.5
    m = torch.zeros(1, H, N, N)
    m[:, :, :n, :n] = torch.randn(1, H, n, n, generator=g) * 3.0 / scale
    m[:, :, :n, n:] = T._SDPA32_PAD_MASK
    m[:, :, n:, n:] = T._SDPA32_PAD_MASK
    up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    qd, md = up(qkv, qdt), up(m, ttnn.float32)
    return qd, md, ttnn.to_torch(qd).double(), ttnn.to_torch(md).double(), n, scale


def reference(q64, m64, n, scale):
    out = torch.zeros(B, n, H, P, dtype=torch.float64)
    for h in range(H):
        q = q64[:, 0, :n, h * P:(h + 1) * P]
        k = q64[:, 0, :n, (H + h) * P:(H + h + 1) * P]
        v = q64[:, 0, :n, (2 * H + h) * P:(2 * H + h + 1) * P]
        s = (q @ k.transpose(-1, -2) + m64[0, h, :n, :n]) * scale
        out[:, :, h] = torch.softmax(s, dim=-1) @ v
    return out.reshape(B, n, H * P)


SERVED = frozenset({"dit_qbox", "dit_mask_chain", "dit_qkvf"})   # Blackhole normal's levers on this call
T._LEVERS = SERVED


def run(qkv, mask, scale, N, *, fid=F.HiFi4, approx=False, k_chunk=None, q_chunk=None, chain=True, boxes=True,
        levers=frozenset()):
    T._LEVERS = SERVED | levers
    try:
        chunk, kc, grid, bx = T._sdpa32_chunks(dev, B, H, N)
    finally:
        T._LEVERS = SERVED
    if q_chunk:
        chunk = q_chunk
        bx = SG.box_split(B, H, N // chunk, grid[0] * grid[1])
        bx = bx[1] if bx else None
    kc = k_chunk or kc
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, N, H * P]), ttnn.float32, ttnn.TILE_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    SG.sdpa(dev, qkv, qkv, qkv, mask, out, chunk, kc, grid, (fid, False, True, False), scale, qkv_fused=H,
            boxes=bx if boxes else None, mask_chain=chain, exp_approx_mode=approx)
    return out


ARMS = (("served", {}), ("dit_q128", {"levers": frozenset({"dit_q128"})}), ("exp_approx", {"approx": True}), ("hifi3", {"fid": F.HiFi3}), ("hifi2", {"fid": F.HiFi2}),
        ("no_chain", {"chain": False}), ("q128", {"q_chunk": 128}), ("k512", {"k_chunk": 512}),
        ("k128", {"k_chunk": 128}))


def timed(fn, n):
    for _ in range(2):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.2) as clk:
        t = time.perf_counter()
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        ms = (time.perf_counter() - t) / n * 1e3
    return ms, clk.summary()


for N in sizes:
    for qdt in (ttnn.bfloat16, ttnn.float32):   # served: bf16 (dit_qkv16); fp32 served-config only, for scale
        qkv, mask, q64, m64, n, scale = inputs(N, qdt)
        ref = reference(q64, m64, n, scale)
        rn = float(ref.pow(2).mean().sqrt())
        base = None
        for name, kw in ARMS:
            if qdt == ttnn.float32 and name != "served" or only and name not in only:
                continue
            res = {"N": N, "tokens": n, "qkv": str(qdt), "arm": name, "arch": T.arch_name()}
            try:
                fn = lambda: run(qkv, mask, scale, N, **kw)  # noqa: E731
                y = ttnn.to_torch(fn()).double().reshape(B, N, H * P)[:, :n]
                y[..., D::P] = 0.0   # the ones lane / pad lanes are the recentre's business, not attention's
                r = ref.clone()
                r[..., D::P] = 0.0
                ms, clk = timed(fn, 50 if N <= 512 else 10)
                e = y - r
                res.update(ms=round(ms, 4), aiclk=clk, rel_rms=float(e.pow(2).mean().sqrt()) / rn,
                           max_abs=float(e.abs().max()))
                if base is None:
                    base = y
                res["equal_served"] = bool((y == base).all())
                res["max_vs_served"] = float((y - base).abs().max())
            except Exception as ex:  # noqa: BLE001
                res["error"] = repr(ex)[:400]
            print(json.dumps(res), flush=True)
            out_f.write(json.dumps(res) + "\n")
            out_f.flush()
        for t in (qkv, mask):
            ttnn.deallocate(t)
