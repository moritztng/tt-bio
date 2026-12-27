#!/usr/bin/env python3
"""WH B0 standalone parity + timing probe for bres_t2_fuse (P1_B_DEPTH=1, 8x8 grid).

Tests OpenDDE v2 (512, cx=128, cz=384) and Mol-1 (512, cx=128, cz=320/448) for both
outgoing (ta=False, tb=False) and incoming (ta=True, tb=True) directions against a
float32 PyTorch reference.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import ttnn
from tt_bio import bres_t2_fuse as f
from tt_bio import tenstorrent as T


def sample_aiclk(chip: int) -> int:
    for p in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        if f"tenstorrent{chip}" in p or p.endswith(f"!{chip}/tt_aiclk"):
            try:
                return int(Path(p).read_text().strip())
            except Exception:
                pass
    paths = sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk"))
    if paths:
        try:
            return int(Path(paths[0]).read_text().strip())
        except Exception:
            pass
    return 0


def torch_ref(a: torch.Tensor, b: torch.Tensor, wp: torch.Tensor, g: torch.Tensor, z: torch.Tensor,
              *, ta: bool, tb: bool, eps: float = 1e-5, bias: torch.Tensor | None = None) -> torch.Tensor:
    # a, b: [B, C, S, S]
    am = a.transpose(-1, -2) if ta else a
    bm = b.transpose(-1, -2) if tb else b
    x = torch.matmul(am.float(), bm.float())  # [B, C, S, S]
    x = x.permute(0, 2, 3, 1).contiguous()    # [B, S, S, C]
    mean = x.mean(dim=-1, keepdim=True)
    xc = x - mean
    var = (xc * xc).mean(dim=-1, keepdim=True)
    xn = xc * torch.rsqrt(var + eps)
    p = torch.matmul(xn, wp.float())          # [B, S, S, Cz]
    if bias is not None:
        p = p + bias.float()
    return z.float() + p * torch.sigmoid(g.float())


def pcc_fn(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = torch.sqrt((af * af).sum() * (bf * bf).sum())
    if denom == 0:
        return 1.0
    return float((af * bf).sum() / denom)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--bias", action="store_true", help="Test folded row-replicated bias (HAS_BIAS=1)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    print(f"device={dev.id()} arch={dev.arch()} grid={grid}", flush=True)

    cases = [
        ("dd_512_cx128_cz384_out", 1, 512, 128, 384, False, False),
        ("dd_512_cx128_cz384_in",  1, 512, 128, 384, True,  True),
        ("m1_512_cx128_cz320_out", 1, 512, 128, 320, False, False),
        ("m1_512_cx128_cz320_in",  1, 512, 128, 320, True,  True),
        ("m1_512_cx128_cz448_out", 1, 512, 128, 448, False, False),
        ("m1_512_cx128_cz448_in",  1, 512, 128, 448, True,  True),
    ]

    results = {"grid": list(grid), "cases": []}
    for name, B, S, Cx, Cz, ta, tb in cases:
        g_gen = torch.Generator().manual_seed(42)
        a_h = torch.randn(B, Cx, S, S, generator=g_gen) * 0.2
        b_h = torch.randn(B, Cx, S, S, generator=g_gen) * 0.2
        wp_h = torch.randn(Cx, Cz, generator=g_gen) * 0.05
        g_h = torch.randn(B, S, S, Cz, generator=g_gen) * 0.5
        z_h = torch.randn(B, S, S, Cz, generator=g_gen) * 0.5
        b_vec = (torch.randn(1, 1, 1, Cz, generator=g_gen) * 0.5) if args.bias else None
        ref = torch_ref(a_h, b_h, wp_h, g_h, z_h, ta=ta, tb=tb, bias=b_vec)

        a_tt = ttnn.from_torch(a_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        b_tt = ttnn.from_torch(b_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        wp_tt = ttnn.from_torch(wp_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bias_tt = (ttnn.from_torch(b_vec.expand(1, 1, 32, Cz).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                   if b_vec is not None else None)
        g_tt = ttnn.from_torch(g_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        z0_tt = ttnn.from_torch(z_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        z_tt = ttnn.clone(z0_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat8_b)
        out = f.fused_bres_t2(a_tt, b_tt, wp_tt, g_tt, z_tt, bias=bias_tt, transpose_a=ta, transpose_b=tb, eps=1e-5, grid=grid)
        ttnn.synchronize_device(dev)
        if out is None:
            print(f"[DECLINE] {name}", flush=True)
            results["cases"].append({"name": name, "status": "decline"})
            continue

        out_h = ttnn.to_torch(out).float()
        finite = bool(torch.isfinite(out_h).all())
        pcc = pcc_fn(out_h, ref)
        max_abs = float((out_h - ref).abs().max())
        rel_rms = float((out_h - ref).norm() / ref.norm())
        delta_rms = float((out_h - z_h).norm())
        ref_delta_rms = float((ref - z_h).norm())

        times = []
        clks = []
        for _ in range(args.reps):
            z_tt = ttnn.clone(z0_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat8_b)
            ttnn.synchronize_device(dev)
            c0 = sample_aiclk(args.chip)
            t0 = time.perf_counter()
            out = f.fused_bres_t2(a_tt, b_tt, wp_tt, g_tt, z_tt, bias=bias_tt, transpose_a=ta, transpose_b=tb, eps=1e-5, grid=grid)
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            c1 = sample_aiclk(args.chip)
            times.append((t1 - t0) * 1000.0)
            clks.extend([c0, c1])
            ttnn.deallocate(z_tt)

        med_ms = statistics.median(times)
        med_clk = int(statistics.median(clks)) if clks else 0
        row = {
            "name": name,
            "status": "ok",
            "finite": finite,
            "pcc": round(pcc, 6),
            "max_abs": round(max_abs, 5),
            "rel_rms": round(rel_rms, 5),
            "delta_rms": round(delta_rms, 3),
            "ref_delta_rms": round(ref_delta_rms, 3),
            "med_ms": round(med_ms, 3),
            "times_ms": [round(x, 3) for x in times],
            "aiclk_med": med_clk,
        }
        results["cases"].append(row)
        print(f"[OK] {name:24s} {med_ms:7.3f} ms  aiclk={med_clk}  pcc={pcc:.6f}  rel_rms={rel_rms:.5f}  max_abs={max_abs:.4f}  finite={finite}", flush=True)

        for t in (a_tt, b_tt, wp_tt, g_tt, z0_tt, bias_tt):
            if t is not None:
                ttnn.deallocate(t)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
