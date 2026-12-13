"""dit_rec_at / dit_rec_k against the shipped recentre, on one device, at the OpenDDE v2 DiT's shapes.

For each (tokens, qkv dtype): o fp32 [5, 1, N, H*P] shaped like a softmax output with the ones lane d carrying
sum_j w ~ 1 - 1e-3, qkv [5, 1, N, 3*H*P]. Runs the shipped composition (`AttentionPairBias._recentre`'s ops), the
addcmul_at variant and the one-program kernel; reports bit equality against the shipped output, the max error of
each against a float64 recentre of the same device inputs, and ms per call (50 calls, one sync) with AICLK sampled
during. With --gate also dit_rec_g: the shipped recentre then the attention gate multiply (`_gate_out`'s
`ttnn.multiply(o, g, input_tensor_b_activations=[SIGMOID])`, fp32) against the one program with the gate, float64
reference `(o + c v) * sigmoid(g)`. Usage (p300: TT_VISIBLE_DEVICES=<card>): python rec_check.py OUT.jsonl [--gate]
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
from tt_bio.addcmul_at import addcmul_at  # noqa: E402
from tt_bio.recentre import recentre_at  # noqa: E402

H, P, D = 16, 64, 48
dev = T.get_device()
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                             packer_l1_acc=False)
out_f = open(sys.argv[1], "a")


def mats():
    sel, bc = torch.zeros(H * P, 32), torch.zeros(32, H * P)
    for h in range(H):
        sel[h * P + D, h] = 1.0
        bc[h, h * P:h * P + D] = 1.0
    up = lambda m: ttnn.from_torch(m, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.float32)  # noqa: E731
    return up(sel), up(bc)


SEL, BC = mats()


def shipped(o, qkv, rec_at=False):
    d = ttnn.rsub(o, 1.0)
    c1 = ttnn.matmul(d, SEL, compute_kernel_config=ckc)
    c = ttnn.matmul(c1, BC, compute_kernel_config=ckc)
    ttnn.deallocate(c1)
    ttnn.deallocate(d)
    if rec_at:
        out = addcmul_at(o, c, qkv, H * P, z_off=2 * H * P, out_dtype=ttnn.float32)
        assert out is not None, "addcmul_at declined"
        ttnn.deallocate(c)
        return out
    v = qkv[..., 2 * H * P:]
    cv = ttnn.multiply(c, v, dtype=ttnn.float32)
    ttnn.deallocate(c)
    ttnn.deallocate(v)
    out = ttnn.add(o, cv, dtype=ttnn.float32)
    ttnn.deallocate(cv)
    return out


GATE = "--gate" in sys.argv


def gated(o, qkv, g):
    r = shipped(o, qkv)
    out = ttnn.multiply(r, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], dtype=ttnn.float32)
    ttnn.deallocate(r)
    return out


def kernel(o, qkv, g=None):
    out = recentre_at(o, qkv, 2 * H * P, H, P, D, ttnn.MathFidelity.HiFi4, gate=g)
    assert out is not None, "recentre_at declined"
    return out


def timed(fn, n=50):
    for _ in range(3):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.5) as clk:
        t = time.perf_counter()
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        ms = (time.perf_counter() - t) / n * 1e3
    return ms, clk.summary()


torch.manual_seed(0)
for N in (1024, 512):
    for qdt in (ttnn.bfloat16, ttnn.float32):
        o_t = torch.randn(5, 1, N, H * P) * 0.5
        o_t[..., D::P] = 1.0 - torch.rand(5, 1, N, H) * 2e-3
        o_t[..., D + 1::P] = 0.0
        q_t = torch.randn(5, 1, N, 3 * H * P) * 30.0          # v carries absolute position, tens of Angstrom
        o = ttnn.from_torch(o_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        qkv = ttnn.from_torch(q_t, dtype=qdt, layout=ttnn.TILE_LAYOUT, device=dev)
        od, qd = ttnn.to_torch(o).double(), ttnn.to_torch(qkv).double()
        v = qd[..., 2 * H * P:]
        cref = torch.zeros_like(od)
        for h in range(H):
            cref[..., h * P:h * P + D] = (1.0 - od[..., h * P + D]).unsqueeze(-1)
        ref = od + cref * v
        res = {"N": N, "qkv": str(qdt), "arch": T.arch_name()}
        arms = (("shipped", lambda: shipped(o, qkv)), ("rec_at", lambda: shipped(o, qkv, True)),
                ("rec_k", lambda: kernel(o, qkv)))
        g = None
        if GATE:
            g = ttnn.from_torch(torch.randn(5, 1, N, H * P) * 3.0, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            ref = ref * torch.sigmoid(ttnn.to_torch(g).double())
            res["gate"] = True
            arms = (("shipped", lambda: gated(o, qkv, g)), ("rec_g", lambda: kernel(o, qkv, g)))
        y0 = ttnn.to_torch(arms[0][1]()).double()
        for name, fn in arms:
            try:
                y = ttnn.to_torch(fn()).double()
                ms, clk = timed(fn)
                res[name] = {"equal_shipped": bool((y == y0).all()), "max_vs_shipped": float((y - y0).abs().max()),
                             "max_vs_f64": float((y - ref).abs().max()), "ms": round(ms, 4), "aiclk": clk}
            except Exception as e:  # noqa: BLE001
                res[name] = {"error": repr(e)}
        print(json.dumps(res), flush=True)
        out_f.write(json.dumps(res) + "\n")
        out_f.flush()
        ttnn.deallocate(o)
        ttnn.deallocate(qkv)
        if g is not None:
            ttnn.deallocate(g)
