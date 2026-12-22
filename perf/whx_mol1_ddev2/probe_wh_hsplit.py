#!/usr/bin/env python3
"""Unit parity probe for pair_swiglu_hsplit (ws_hsplit / ws_hsplit_mmred / ws_hsplit_wmc / ws_hsplit_seed)
and pair_swiglu_ws (ws_l1acc) on Wormhole against float64 reference.
"""
from __future__ import annotations

import json
import torch
import ttnn

from tt_bio import pair_swiglu_ws as W, tenstorrent as T


def _metrics(got: torch.Tensor, ref: torch.Tensor) -> dict:
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    diff = (g - r).abs()
    denom = r.norm().clamp_min(1e-12)
    pcc = float(torch.corrcoef(torch.stack([g, r]))[0, 1].item()) if g.numel() > 1 else 1.0
    finite = bool(torch.isfinite(g).all().item())
    return {
        "finite": finite,
        "pcc": round(pcc, 6),
        "rel_rms": round(float((g - r).norm() / denom), 6),
        "max_abs": round(float(diff.max()), 5),
    }


def _ref_swiglu(x, gamma, beta, parts_h):
    xf = x.double()
    m = xf.mean(-1, keepdim=True)
    v = (xf - m).pow(2).mean(-1, keepdim=True)
    xn = (xf - m) * torch.rsqrt(v + 1e-5) * gamma.double() + beta.double()
    acc = torch.zeros_like(xf)
    for w12, w3 in parts_h:
        h = w12.shape[1] // 2
        w1 = w12[:, :h].double()
        w2 = w12[:, h:].double()
        acc = acc + (torch.nn.functional.silu(xn @ w1) * (xn @ w2)) @ w3.double()
    return xf + acc


def _run_case(dev, mt, C, H_chunk, n_chunks, wdtype, mmred, wmc, seed):
    torch.manual_seed(123 + C + n_chunks)
    M = mt * 32
    x_h = (torch.randn(M, C) * 0.5).to(torch.bfloat16)
    g_h = (torch.ones(C) + torch.randn(C) * 0.1).to(torch.bfloat16)
    b_h = (torch.randn(C) * 0.1).to(torch.bfloat16)
    parts_h = []
    parts_tt = []
    for _ in range(n_chunks):
        w12_h = (torch.randn(C, 2 * H_chunk) * (1.0 / C**0.5)).to(torch.bfloat16)
        w3_h = (torch.randn(H_chunk, C) * (1.0 / H_chunk**0.5)).to(torch.bfloat16)
        parts_h.append((w12_h, w3_h))
        parts_tt.append((
            ttnn.from_torch(w12_h, dtype=wdtype, layout=ttnn.TILE_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            ttnn.from_torch(w3_h, dtype=wdtype, layout=ttnn.TILE_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        ))
    ref = _ref_swiglu(x_h, g_h, b_h, parts_h)
    x_tt = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    g_tt = ttnn.from_torch(g_h.reshape(1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b_tt = ttnn.from_torch(b_h.reshape(1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    lvs = set()
    if mmred:
        lvs.add("ws_hsplit_mmred")
    if wmc:
        lvs.add("ws_hsplit_wmc")
    if seed:
        lvs.add("ws_hsplit_seed")
    with T.levers(lvs):
        elig = W.hsplit_eligible(x_tt, parts_tt, (g_tt, b_tt, 1e-5))
        rec = {"M": M, "C": C, "H": H_chunk, "n": n_chunks, "wdtype": str(wdtype).split(".")[-1],
               "mmred": mmred, "wmc": wmc, "seed": seed, "elig": elig}
        if elig:
            fid = ttnn.MathFidelity.HiFi2 if wdtype == ttnn.bfloat8_b else ttnn.MathFidelity.HiFi4
            out_tt = W.pair_swiglu_hsplit(x_tt, parts_tt, (g_tt, b_tt, 1e-5), fid)
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out_tt).float()
            rec["metrics"] = _metrics(got, ref)
    print("HSPLIT", json.dumps(rec), flush=True)
    for w12, w3 in parts_tt:
        ttnn.deallocate(w12)
        ttnn.deallocate(w3)
    for t in (x_tt, g_tt, b_tt):
        ttnn.deallocate(t)


def main():
    dev = T.get_device()
    print("GRID", dev.compute_with_storage_grid_size(), flush=True)
    # OpenDDE v2 c_z=384 (H=1536, 4x384 or 2x768) and c_z=512 (H=2048, 4x512 or 8x256)
    # Mol-1 c_z=320 (H=1280) and c_z=448 (H=1792)
    configs = [
        (32, 384, 384, 4, ttnn.bfloat16),
        (32, 384, 384, 4, ttnn.bfloat8_b),
        (32, 512, 256, 8, ttnn.bfloat16),
        (32, 512, 512, 4, ttnn.bfloat8_b),
        (32, 320, 320, 4, ttnn.bfloat8_b),
        (32, 448, 224, 8, ttnn.bfloat8_b),
    ]
    for mt, C, H, n, wdt in configs:
        for mmred, wmc, seed in ((False, False, False), (True, False, False),
                                 (False, True, False), (False, False, True)):
            try:
                _run_case(dev, mt, C, H, n, wdt, mmred, wmc, seed)
            except Exception as e:
                print("HSPLIT_ERR", json.dumps({"C": C, "H": H, "n": n, "wdt": str(wdt),
                      "mmred": mmred, "wmc": wmc, "seed": seed, "err": str(e)[:200]}), flush=True)
    print("HSPLIT_DONE", flush=True)


if __name__ == "__main__":
    main()
