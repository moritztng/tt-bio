"""Ablation + parity + microbench for pair_swiglu_chain v2 optimizations on BH."""

import os
import time
import torch
import torch.nn.functional as F
import ttnn

from tt_bio import pair_swiglu_chain as PWC
from tt_bio.tenstorrent import get_device


def _make_stages(dev, kt=4, ct=4, nhs=(8, 8, 16, 16), seed=0):
    torch.manual_seed(seed)
    c = kt * 32
    stages, stages_g, stages_gh, raw = [], [], [], []
    for nh in nhs:
        h = nh * 32
        w12 = torch.randn(c, 2 * h, dtype=torch.bfloat16) * (c ** -0.5)
        w3 = torch.randn(h, c, dtype=torch.bfloat16) * (h ** -0.5)
        g = torch.randn(1, c, dtype=torch.bfloat16) * 0.1 + 1.0
        w12_g = (g.float().transpose(0, 1) * w12.float())
        w12_gh = w12_g.clone()
        w12_gh[:, :h] *= 0.5
        raw.append((w12.float(), w3.float(), g.float()))
        tw3 = ttnn.from_torch(w3, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tg = ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        stages.append((
            ttnn.from_torch(w12, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
            tw3, tg,
        ))
        stages_g.append((
            ttnn.from_torch(w12_g.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
            tw3, tg,
        ))
        stages_gh.append((
            ttnn.from_torch(w12_gh.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
            tw3, tg,
        ))
    return tuple(stages), tuple(stages_g), tuple(stages_gh), raw


def _pt_ref(z0_t, raw, eps=1e-6):
    z = z0_t.float()
    z3 = None
    for s, (w12, w3, g) in enumerate(raw):
        rms = torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps)
        xn = z * rms * g
        gv = xn @ w12
        h = w3.shape[0]
        hid = F.silu(gv[..., :h]) * gv[..., h:]
        z = z + hid @ w3
        if s == 2:
            z3 = z.clone()
    return z3, z


def _set_env(fv2=0, ng=0, sb=0, hr=0, ab=0, fr=0, wh=0, ll=0):
    os.environ["RFD3_PAIR_CHAIN_FAST_VAR"] = "0"
    os.environ["RFD3_PAIR_CHAIN_FV2"] = str(fv2)
    os.environ["RFD3_PAIR_CHAIN_NO_GAMMA"] = str(ng)
    os.environ["RFD3_PAIR_CHAIN_SILU_BATCH"] = str(sb)
    os.environ["RFD3_PAIR_CHAIN_HOIST_RECONFIG"] = str(hr)
    os.environ["RFD3_PAIR_CHAIN_ALL_BF16"] = str(ab)
    os.environ["RFD3_PAIR_CHAIN_FAST_RSQRT"] = str(fr)
    os.environ["RFD3_PAIR_CHAIN_W1_HALF"] = str(wh)
    os.environ["RFD3_PAIR_CHAIN_LN_LOFI"] = str(ll)


def _bench(dev, fn, warm=15, reps=60):
    for _ in range(warm):
        fn()
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e6 / reps


def _stats(a, b):
    d = (a - b).abs()
    rms = a.pow(2).mean().sqrt() + 1e-12
    return float(d.max()), float(d.pow(2).mean().sqrt() / rms)


def main():
    dev = get_device()
    print(f"arch={dev.arch()} grid={dev.compute_with_storage_grid_size()}")
    kt = ct = 4
    nhs = (8, 8, 16, 16)
    stages, stages_g, stages_gh, raw = _make_stages(dev, kt, ct, nhs)

    B, I, J = 1, 685, 685
    torch.manual_seed(1)
    z0_t = torch.randn(B, I, J, kt * 32, dtype=torch.bfloat16)
    _, pt4 = _pt_ref(z0_t, raw)

    z0 = ttnn.from_torch(z0_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    z3_ref = ttnn.empty_like(z0, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z4_ref = ttnn.empty_like(z0, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z3_out = ttnn.empty_like(z0, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z4_out = ttnn.empty_like(z0, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # Warm up AICLK first!
    _set_env()
    for _ in range(30):
        PWC.run(z0, stages, z3_ref, z4_ref, fidelity=ttnn.MathFidelity.HiFi2, silu_poly=3, el_fid=ttnn.MathFidelity.HiFi2)
    ttnn.synchronize_device(dev)

    # (name, fv2, ng, sb, hr, ab, fr, wh, ll)
    configs = [
        ("base",         0, 0, 0, 0, 0, 0, 0, 0),
        ("fv2+ng+sb+hr", 1, 1, 1, 1, 0, 0, 0, 0),
        ("+ab",          1, 1, 1, 1, 1, 0, 0, 0),
        ("+ab+fr",       1, 1, 1, 1, 1, 1, 0, 0),
        ("+ab+fr+wh",    1, 1, 1, 1, 1, 1, 1, 0),
        ("+ab+fr+wh+ll", 1, 1, 1, 1, 1, 1, 1, 1),
        ("base+ll",      0, 0, 0, 0, 0, 0, 0, 1),
    ]

    for fname, fid in [("hifi2", ttnn.MathFidelity.HiFi2), ("lofi", ttnn.MathFidelity.LoFi)]:
        print(f"\n=== [{B}x{I}x{J} {fname}] ===")
        t_base = None
        for name, fv2, ng, sb, hr, ab, fr, wh, ll in configs:
            _set_env(fv2, ng, sb, hr, ab, fr, wh, ll)
            st = stages_gh if wh else (stages_g if ng else stages)
            PWC.run(z0, st, z3_out, z4_out, fidelity=fid, silu_poly=3, el_fid=fid)
            ttnn.synchronize_device(dev)
            o4 = ttnn.to_torch(z4_out).float()
            m4_p, rel4_p = _stats(pt4, o4)
            t = _bench(dev, lambda: PWC.run(z0, st, z3_out, z4_out, fidelity=fid, silu_poly=3, el_fid=fid))
            if t_base is None:
                t_base = t
            print(
                f"  {name:14s}: {t:7.1f} us ({t - t_base:+7.1f} us, {(t - t_base) / t_base * 100:+6.2f}%) | "
                f"vs pt32 z4 max={m4_p:.3e} rel={rel4_p:.3e}"
            )
    for t in (z0, z3_ref, z4_ref, z3_out, z4_out):
        ttnn.deallocate(t)


if __name__ == "__main__":
    main()
