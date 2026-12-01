"""The token DiT's `_sdpa32_fused` at OpenDDE v2's served Blackhole shapes: what the mask-add pass costs, and `dit_mask_dest`.

Shapes as served: 5 samples, 16 heads of 48 lanes padded to 64, the apb_qkvg row [5, 1, N, 4096] bf16 (q, k, v, then the
gate columns the SDPA does not read) at N = 512 / 1024 / 2048 (462 / 926 / 1924 tokens), mask [1, 16, N, N] fp32 in
the finish_bias form. Arms:
    served     the wheel's compute kernel (what ships)
    vkernel    tt_bio's own compute kernel without the lever's define: must equal served bit for bit
    no_mask    that kernel with neither the mask copy nor the mask add (time only: the bound of the lever)
    mask_dest  dit_mask_dest: the mask copied into the dest the QK matmul accumulates onto
    mask16, mask16_dest   the same two with the mask uploaded bf16 (dit_mask_bf16; error is against the fp32 mask)
    SDPA_STAGE_MODE=kvres: dit_kv_res beside its base on the mcast and the bf16-mask mcast kernel (`ARMS_KVRES`)
    no_exp     own kernel without the exponential (time only: the SFPU exp's share)
    hifi2      served at HiFi2 (the two matmuls' share: two of four fidelity phases)
Each arm: ms a call (one sync over n calls) with AICLK sampled during, rel_rms / max_abs against a float64 attention on
the real rows. Time only, no profiler. Usage (p300: TT_VISIBLE_DEVICES=<card>):
    python sdpa_stage.py OUT.jsonl [N ...]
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
REAL = {2048: 1924, 1024: 926, 512: 462}
dev = T.get_device()
out_f = open(sys.argv[1], "a")
sizes = [int(a) for a in sys.argv[2:]] or [1024, 2048, 512]
SERVED = frozenset({"dit_qbox", "dit_mask_chain", "dit_qkvf", "dit_q128"})   # Blackhole normal's levers on this call
T._LEVERS = SERVED


def inputs(N):
    g = torch.Generator().manual_seed(N)
    n = REAL[N]
    qkv = torch.zeros(B, 1, N, 4 * H * P)
    for part, s in ((0, 0.35), (1, 0.35), (2, 1.0)):
        x = torch.randn(B, 1, n, H, P, generator=g) * s
        x[..., D:] = 0.0
        if part == 2:
            x[..., D] = 1.0
        qkv[:, :, :n, part * H * P:(part + 1) * H * P] = x.reshape(B, 1, n, H * P)
    qkv[:, :, :n, 3 * H * P:] = torch.randn(B, 1, n, H * P, generator=g)   # gate columns, not read here
    scale = D ** -0.5
    m = torch.zeros(1, H, N, N)
    m[:, :, :n, :n] = torch.randn(1, H, n, n, generator=g) * 3.0 / scale
    m[:, :, :n, n:] = T._SDPA32_PAD_MASK
    m[:, :, n:, n:] = T._SDPA32_PAD_MASK
    up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    qd, md = up(qkv, ttnn.bfloat16), up(m, ttnn.float32)
    return (qd, md, up(m, ttnn.bfloat16), up(m, ttnn.bfloat8_b),
            ttnn.to_torch(qd).double(), ttnn.to_torch(md).double(), n, scale)


def reference(q64, m64, n, scale, mask=True):
    out = torch.zeros(B, n, H, P, dtype=torch.float64)
    for h in range(H):
        q = q64[:, 0, :n, h * P:(h + 1) * P]
        k = q64[:, 0, :n, (H + h) * P:(H + h + 1) * P]
        v = q64[:, 0, :n, (2 * H + h) * P:(2 * H + h + 1) * P]
        s = q @ k.transpose(-1, -2)
        if mask:
            s = s + m64[0, h, :n, :n]
        out[:, :, h] = torch.softmax(s * scale, dim=-1) @ v
    return out.reshape(B, n, H * P)


def run(qkv, mask, scale, N, fid=ttnn.MathFidelity.HiFi4, **kw):
    chunk, kc, grid, bx = T._sdpa32_chunks(dev, B, H, N)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, N, H * P]), ttnn.float32, ttnn.TILE_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    SG.sdpa(dev, qkv, qkv, qkv, mask, out, chunk, kc, grid, (fid,) + tuple(T._SDPA32_CKC[1:]), scale, qkv_fused=H, boxes=bx,
            mask_chain=N >= 512, **kw)
    return out


ARMS_STAGE = (("served", {}), ("vkernel", {"mask_preload": "kernel"}),
              ("no_mask", {"mask_preload": True, "defines_extra": {"ABLATE_MASK_PRELOAD": 1}}),
              ("mask_dest", {"mask_preload": True}), ("mask16", {"m16": True}),
              ("mask16_dest", {"m16": True, "mask_preload": True}),
              ("no_exp", {"mask_preload": "kernel", "defines_extra": {"ABLATE_EXP": 1}}),
              ("hifi2", {"fid": ttnn.MathFidelity.HiFi2}), ("served2", {}))
ARMS_MCAST = (
    ("served", {}),
    ("no_barrier", {"defines_extra": {"READER_BARRIER_T": 1024}}),
    ("mcast_bar2", {"mask_mcast": True, "defines_extra": {"READER_BARRIER_T": 2}}),
    ("mcast", {"mask_mcast": True}),
    ("mask16", {"m16": True}),
    ("mask16_mcast", {"m16": True, "mask_mcast": True}),
    ("mask16_mcast_dest", {"m16": True, "mask_mcast": True, "mask_preload": True}),
    ("mask16_mcast_hifi2", {"m16": True, "mask_mcast": True, "fid": ttnn.MathFidelity.HiFi2}),
    ("mask8", {"m8": True}),
    ("mask8_mcast", {"m8": True, "mask_mcast": True}),
    ("no_mask_read", {"defines_extra": {"ABLATE_MASK_READ": 1, "READER_BARRIER_T": 1024}}),
    ("served2", {}),
)
ARMS_MCAST2 = (
    ("served", {}),
    ("mcast", {"mask_mcast": True}),
    ("mask16", {"m16": True}),
    ("mask16_mcast", {"m16": True, "mask_mcast": True}),
    ("mask16_mcast_bar4", {"m16": True, "mask_mcast": True, "defines_extra": {"READER_BARRIER_T": 4}}),
    ("mask16_mcast_bar8", {"m16": True, "mask_mcast": True, "defines_extra": {"READER_BARRIER_T": 8}}),
    ("mask16_mcast_hifi2", {"m16": True, "mask_mcast": True, "fid": ttnn.MathFidelity.HiFi2}),
    ("served2", {}),
)
# dit_kv_res (K/V resident in L1 over a core's q chunks) on the S14 (`mcast`) and S15 (`mask16_mcast`) kernels. "vs"
# names the arm an output must equal; `kv_no_mask_read` is the compute + q/out floor under the lever (time only).
ARMS_KVRES = (
    ("mcast", {"mask_mcast": True}),
    ("mcast_kv", {"mask_mcast": True, "kv_resident": True, "vs": "mcast"}),
    ("mask16_mcast", {"m16": True, "mask_mcast": True}),
    ("mask16_mcast_kv", {"m16": True, "mask_mcast": True, "kv_resident": True, "vs": "mask16_mcast"}),
    ("kv_no_mask_read", {"mask_mcast": True, "kv_resident": True,
                         "defines_extra": {"ABLATE_MASK_READ": 1, "READER_BARRIER_T": 1024}}),
    ("mcast_kv2", {"mask_mcast": True, "kv_resident": True, "vs": "mcast"}),
    ("mcast2", {"mask_mcast": True, "vs": "mcast"}),
)
_MODE = os.environ.get("SDPA_STAGE_MODE", "")
ARMS = {"mcast2": ARMS_MCAST2, "mcast": ARMS_MCAST, "kvres": ARMS_KVRES}.get(_MODE, ARMS_STAGE)
TIME_ONLY = ("no_mask", "no_exp", "no_mask_read", "kv_no_mask_read")   # their output is wrong by construction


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
    qkv, mask, mask16, mask8, q64, m64, n, scale = inputs(N)
    ref = reference(q64, m64, n, scale)
    ref[..., D::P] = 0.0   # the ones lane / pad lanes are the recentre's business, not attention's
    rn = float(ref.pow(2).mean().sqrt())
    base, outs = None, {}
    for name, kw in ARMS:
        res = {"N": N, "tokens": n, "arm": name, "arch": T.arch_name(), "chunks": str(T._sdpa32_chunks(dev, B, H, N)[:3])}
        try:
            kw = dict(kw)
            vs = kw.pop("vs", None)
            mk = mask8 if kw.pop("m8", False) else (mask16 if kw.pop("m16", False) else mask)
            fn = lambda: run(qkv, mk, scale, N, **kw)  # noqa: E731
            y = ttnn.to_torch(fn()).double().reshape(B, N, H * P)[:, :n]
            y[..., D::P] = 0.0
            ms, clk = timed(fn, 1500 if N <= 512 else 500 if N <= 1024 else 200)   # >= 0.4 s a timed block: several clock samples
            res.update(ms=round(ms, 4), aiclk=clk)
            if name not in TIME_ONLY:
                e = y - ref
                res.update(rel_rms=float(e.pow(2).mean().sqrt()) / rn, max_abs=float(e.abs().max()),
                           finite=bool(torch.isfinite(y).all()))
                if base is None:
                    base = y
                res["equal_served"] = bool((y == base).all())
                res["max_vs_served"] = float((y - base).abs().max())
                outs[name] = y
                if vs:
                    res.update(vs=vs, equal_vs=bool((y == outs[vs]).all()), kv_resident_builds=list(SG.KV_RESIDENT_BUILDS))
        except Exception as ex:  # noqa: BLE001
            res["error"] = repr(ex)[:600]
        print(json.dumps(res), flush=True)
        out_f.write(json.dumps(res) + "\n")
        out_f.flush()
    for t in (qkv, mask, mask16, mask8):
        ttnn.deallocate(t)
