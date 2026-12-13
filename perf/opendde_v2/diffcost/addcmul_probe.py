"""Does ttnn.addcmul compute a + b * c when the operands' dtypes differ?

Bet 2 (59a208216) wrote the recentre as addcmul(o fp32, c fp32, v bf16) and the 7zj4 fold came back with bond rms
4-64 A. ttnn's addcmul checks only input_a's dtype before taking the LLK ternary path. This compares, against float64
on the host: the mixed-dtype addcmul, the same with v typecast to fp32, the unfused multiply+add bet 1 shipped, and
bet 4's all-fp32 renormalise addcmul(o, c, o). Run on a booked card:
    TT_VISIBLE_DEVICES=N timeout 300 python addcmul_probe.py
"""
import torch
import ttnn
from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()
from tt_bio import tenstorrent as tt  # noqa: E402

dev = tt.get_device()
torch.manual_seed(0)


def up(x, dt):
    return ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt)


def rel(got, ref):
    g = ttnn.to_torch(got).double()
    return float((g - ref).abs().max() / ref.abs().max())


for shape in [(1, 1, 512, 1024), (5, 16, 512, 64)]:
    o = torch.randn(shape) * 50
    c = torch.randn(shape) * 1e-3
    v = torch.randn(shape).bfloat16().float() * 50
    o_, c_, v16, v32 = up(o, ttnn.float32), up(c, ttnn.float32), up(v, ttnn.bfloat16), up(v, ttnn.float32)
    ref = o.double() + c.double() * v.double()
    ren = o.double() * (1 + c.double())
    rows = {
        "addcmul(o32, c32, v16)": rel(ttnn.addcmul(o_, c_, v16, value=1.0), ref),
        "addcmul(o32, c32, v32)": rel(ttnn.addcmul(o_, c_, v32, value=1.0), ref),
        "add(o32, multiply(c32, v16, fp32))": rel(ttnn.add(o_, ttnn.multiply(c_, v16, dtype=ttnn.float32),
                                                           dtype=ttnn.float32), ref),
        "addcmul(o32, c32, o32) renormalise": rel(ttnn.addcmul(o_, c_, o_, value=1.0), ren),
        "add(o32, multiply(c32, o32)) renormalise": rel(ttnn.add(o_, ttnn.multiply(c_, o_)), ren),
    }
    for k, r in rows.items():
        print(f"{shape} {k:44s} max rel err {r:.3e}", flush=True)
ttnn.close_device(dev)
print("PROBE-DONE")
