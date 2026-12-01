"""Token DiT AdaLN module probe at OpenDDE v2's served Blackhole shapes: `dit_adaln_m5` vs shipped `layer_norm + addcmul_at`.

Shapes as served: a [5, N, 768] fp32, scale / shift column windows at offset 768 of [1, N, 48*768] fp32
(the exact `dit_shoist` wide conditioning stride), bf16 output, at N = 512 / 1024 / 2048 (BH 256 / 512 / 1024).
Arms:
    stock      shipped ttnn.layer_norm(HiFi4, fp32_dest_acc) + _addcmul_at -> bf16
    m5_loop    adaln_m5.adaln(..., mcast=False) (RH-core sample loop, 1x scale/shift DRAM read)
    m5_mcast   adaln_m5.adaln(..., mcast=True)  (5-core strip multicast, 1x scale/shift DRAM read)
    stock2     repeat stock for clock/thermal drift check
Each arm records us/call over >= 0.5 s with in-block AICLK, rel_rms / max_abs vs float64 on both
centered (mean 0) and shifted (mean 10) inputs, and exact-bf16 match rate vs stock.
Usage (p300: TT_VISIBLE_DEVICES=<card>):
    python adaln_probe.py OUT.jsonl [N ...]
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
from tt_bio import adaln_m5 as AM  # noqa: E402

B, C, NB, EPS = 5, 768, 48, 1e-5
OFF = 768  # non-zero window offset to exercise column window addressing
dev = T.get_device()
out_f = open(sys.argv[1], "a")
sizes = [int(a) for a in sys.argv[2:]] or [1024, 2048, 512]
CKC = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
)


def make_inputs(N, mean_shift=0.0):
    g = torch.Generator().manual_seed(N + int(mean_shift * 100))
    a = torch.randn(B, N, C, generator=g, dtype=torch.float32) + mean_shift
    wide_sc = torch.randn(1, N, NB * C, generator=g, dtype=torch.float32)
    wide_sh = torch.randn(1, N, NB * C, generator=g, dtype=torch.float32)
    # Realistic sigmoid scale in (0, 1) and shift ~ N(0, 1)
    wide_sc = torch.sigmoid(wide_sc)
    up = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    ad, scd, shd = up(a), up(wide_sc), up(wide_sh)
    a64 = ttnn.to_torch(ad).double()
    sc64 = ttnn.to_torch(scd)[:, :, OFF:OFF + C].double()
    sh64 = ttnn.to_torch(shd)[:, :, OFF:OFF + C].double()
    return ad, scd, shd, a64, sc64, sh64


def reference(a64, sc64, sh64):
    mu = a64.mean(dim=-1, keepdim=True)
    var = ((a64 - mu) ** 2).mean(dim=-1, keepdim=True)
    ln = (a64 - mu) * torch.rsqrt(var + EPS)
    return sh64 + ln * sc64


def run_stock(a, sc_t, sh_t):
    an = ttnn.layer_norm(a, epsilon=EPS, compute_kernel_config=CKC)
    out = T._addcmul_at(sh_t, an, sc_t, C, x_off=OFF, z_off=OFF, out_dtype=ttnn.bfloat16)
    ttnn.deallocate(an)
    return out


def timed(fn, n):
    for _ in range(3):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.2) as clk:
        t = time.perf_counter()
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        us = (time.perf_counter() - t) / n * 1e6
    return us, clk.summary()


for N in sizes:
    ad, scd, shd, a64, sc64, sh64 = make_inputs(N, 0.0)
    ref = reference(a64, sc64, sh64)
    rn = float(ref.pow(2).mean().sqrt())
    sc_win = T._ColWin(scd, OFF, C)
    sh_win = T._ColWin(shd, OFF, C)

    # Shifted-mean tensor for precision stress test (mean=10, std=1)
    g_s = torch.Generator().manual_seed(N + 1000)
    a_s = torch.randn(B, N, C, generator=g_s, dtype=torch.float32) + 10.0
    ad_s = ttnn.from_torch(a_s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    a64_s = ttnn.to_torch(ad_s).double()
    ref_s = reference(a64_s, sc64, sh64)
    rn_s = float(ref_s.pow(2).mean().sqrt())

    arms = (
        ("stock", lambda a=ad: run_stock(a, scd, shd)),
        ("m5_loop", lambda a=ad: AM.adaln(a, sc_win, sh_win, EPS, ttnn.bfloat16, mcast=False)),
        ("m5_mcast", lambda a=ad: AM.adaln(a, sc_win, sh_win, EPS, ttnn.bfloat16, mcast=True)),
        ("stock2", lambda a=ad: run_stock(a, scd, shd)),
    )
    arms_s = {
        "stock": lambda: run_stock(ad_s, scd, shd),
        "m5_loop": lambda: AM.adaln(ad_s, sc_win, sh_win, EPS, ttnn.bfloat16, mcast=False),
        "m5_mcast": lambda: AM.adaln(ad_s, sc_win, sh_win, EPS, ttnn.bfloat16, mcast=True),
        "stock2": lambda: run_stock(ad_s, scd, shd),
    }

    base = None
    iters = 5000 if N <= 512 else 3000 if N <= 1024 else 1500
    for name, fn in arms:
        res = {"N": N, "arm": name, "arch": T.arch_name()}
        try:
            out_t = fn()
            if out_t is None:
                res["declined"] = True
            else:
                y = ttnn.to_torch(out_t).double()
                ttnn.deallocate(out_t)
                out_st = arms_s[name]()
                ys = ttnn.to_torch(out_st).double()
                ttnn.deallocate(out_st)

                us, clk = timed(fn, iters)
                e = y - ref
                es = ys - ref_s
                res.update(
                    us=round(us, 2),
                    aiclk=clk,
                    rel_rms_f64=float(e.pow(2).mean().sqrt()) / rn,
                    max_abs_f64=float(e.abs().max()),
                    rel_rms_f64_shift10=float(es.pow(2).mean().sqrt()) / rn_s,
                    max_abs_f64_shift10=float(es.abs().max()),
                    finite=bool(torch.isfinite(y).all() and torch.isfinite(ys).all()),
                )
                if base is None:
                    base = y
                res["frac_eq_stock"] = float((y == base).float().mean())
                res["max_vs_stock"] = float((y - base).abs().max())
        except Exception as ex:  # noqa: BLE001
            res["error"] = repr(ex)[:600]
        print(json.dumps(res), flush=True)
        out_f.write(json.dumps(res) + "\n")
        out_f.flush()
    for t in (ad, ad_s, scd, shd):
        ttnn.deallocate(t)
