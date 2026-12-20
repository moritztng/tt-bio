"""Synced warmed op-level ABBA benchmark for fused `opm_prologue` on Blackhole."""
from __future__ import annotations

import math
import time
import torch
import ttnn

from tt_bio import opm_prologue as OP
from tt_bio.tenstorrent import (
    CORE_GRID_MAIN, get_device, msa_rows_mask, opm_flat_b, permute_120,
)


def _to_tt(t: torch.Tensor, dev):
    return ttnn.from_torch(
        t.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _baseline_prologue(chunks, masks, norm_w, norm_b, wa, wb, scale, ckc):
    a_parts, b_parts = [], []
    for xc, mc in zip(chunks, masks):
        m = ttnn.layer_norm(xc, weight=norm_w, bias=norm_b, epsilon=1e-5, compute_kernel_config=ckc)
        ac = ttnn.linear(m, wa, compute_kernel_config=ckc, core_grid=CORE_GRID_MAIN)
        bc = ttnn.linear(m, wb, compute_kernel_config=ckc, core_grid=CORE_GRID_MAIN)
        ttnn.deallocate(m)
        if mc is not None:
            ac = ttnn.multiply_(ac, mc)
        a_parts.append(ac)
        b_parts.append(bc)
    if len(a_parts) == 1:
        a, b = a_parts[0], b_parts[0]
    else:
        a = ttnn.concat(a_parts, dim=0)
        for p in a_parts:
            ttnn.deallocate(p)
        b = ttnn.concat(b_parts, dim=0)
        for p in b_parts:
            ttnn.deallocate(p)
    a = permute_120(a)
    b = opm_flat_b(permute_120(b))
    a = ttnn.multiply_(a, scale)
    return a, b


def _time_fn(dev, fn, n_warm=2, n_iters=6):
    for _ in range(n_warm):
        a, b = fn()
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        a, b = fn()
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1000.0 / n_iters


def main():
    dev = get_device()
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    I, c_m = 512, 64
    gen = torch.Generator().manual_seed(42)
    g = (1.0 + 0.1 * torch.randn(c_m, generator=gen)).to(torch.bfloat16)
    be = (0.05 * torch.randn(c_m, generator=gen)).to(torch.bfloat16)
    wa = (torch.randn(c_m, 32, generator=gen) / math.sqrt(c_m)).to(torch.bfloat16)
    wb = (torch.randn(c_m, 32, generator=gen) / math.sqrt(c_m)).to(torch.bfloat16)

    g_tt = _to_tt(g.reshape(1, c_m), dev)
    be_tt = _to_tt(be.reshape(1, c_m), dev)
    wa_tt = _to_tt(wa, dev)
    wb_tt = _to_tt(wb, dev)
    w_ab, bias_ab = OP.prepare_weights(g_tt, be_tt, wa_tt, wb_tt)

    for S, chunk_sz in [(512, 512), (1024, 512), (2048, 512), (4096, 512), (9952, 512)]:
        n_valid = int(S * 0.9)
        scale = 1.0 / n_valid
        x = torch.randn(S, I, c_m, generator=gen, dtype=torch.bfloat16)
        mask = msa_rows_mask(n_valid, S).to(torch.bfloat16)
        chunks = [_to_tt(x[s:min(S, s + chunk_sz)], dev) for s in range(0, S, chunk_sz)]
        masks = [_to_tt(mask[s:min(S, s + chunk_sz)], dev) for s in range(0, S, chunk_sz)]

        def run_base():
            return _baseline_prologue(chunks, masks, g_tt, be_tt, wa_tt, wb_tt, scale, ckc)

        def run_fused():
            return OP.run_all(list(zip(chunks, masks)), S, I, w_ab, bias_ab, scale=scale, compute_kernel_config=ckc)

        # Warm + ABBA
        OP.BG_CPU = True
        OP._CACHE.clear()
        a1 = _time_fn(dev, run_base)
        b1 = _time_fn(dev, run_fused)
        b2 = _time_fn(dev, run_fused)
        a2 = _time_fn(dev, run_base)
        am, bm = 0.5 * (a1 + a2), 0.5 * (b1 + b2)

        # Also check BG_CPU=False (local NOC scatter)
        OP.BG_CPU = False
        OP._CACHE.clear()
        n1 = _time_fn(dev, run_fused)
        OP.BG_CPU = True
        OP._CACHE.clear()

        bytes_min = S * I * (c_m + 64) * 2
        bw = (bytes_min / 1e9) / (bm / 1e3)
        print(f"S={S:4d} (chunks={len(chunks):2d}): base={am:6.2f} ms (A1={a1:.2f} A2={a2:.2f}) | "
              f"fused_cpu={bm:5.2f} ms (B1={b1:.2f} B2={b2:.2f}) | fused_noc={n1:5.2f} ms | "
              f"speedup={am / bm:5.2f}x (-{am - bm:5.2f} ms) | eff_DRAM={bw:5.1f} GB/s")

        for t in chunks + masks:
            ttnn.deallocate(t)


if __name__ == "__main__":
    main()
