"""Parity, microbenchmark, and gating tests for RFD3_PAIR_WS_LUT2 (pair_swiglu_ws silu_poly=3 vs silu_poly=2)."""

from __future__ import annotations

import time

import pytest
import torch

from tt_bio.envflags import env_flag


def test_rfd3_pair_ws_lut2_default_gating(monkeypatch):
    import tt_bio.rfd3.model as M

    monkeypatch.setattr(M, "_PAIR_WS_LUT2", None)
    monkeypatch.setattr(M, "is_wormhole", lambda: False)
    assert M._pair_ws_lut2_on() is True
    monkeypatch.setattr(M, "is_wormhole", lambda: True)
    assert M._pair_ws_lut2_on() is False

    monkeypatch.setattr(M, "_PAIR_WS_LUT2", False)
    monkeypatch.setattr(M, "is_wormhole", lambda: False)
    assert M._pair_ws_lut2_on() is False

    monkeypatch.setattr(M, "_PAIR_WS_LUT2", True)
    monkeypatch.setattr(M, "is_wormhole", lambda: True)
    assert M._pair_ws_lut2_on() is True


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    d = float(af.norm() * bf.norm())
    return float((af @ bf) / d) if d > 0 else 1.0


def _rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (a.float() - ref.float()).pow(2).mean().sqrt()
    denom = ref.float().pow(2).mean().sqrt().clamp_min(1e-8)
    return float(diff / denom)


def _bench_ms(dev, WS, x_src, w12, w3, gamma, fid, silu_poly, pack_silu, warm=3, reps=12):
    import ttnn

    x = ttnn.clone(x_src)
    for _ in range(warm):
        WS.pair_swiglu(x, w12, w3, fid, silu_poly=silu_poly, ln=(gamma, None, 1e-6), resid=x, pack_silu=pack_silu)
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        WS.pair_swiglu(x, w12, w3, fid, silu_poly=silu_poly, ln=(gamma, None, 1e-6), resid=x, pack_silu=pack_silu)
        ttnn.synchronize_device(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    ttnn.deallocate(x)
    ts.sort()
    return ts[len(ts) // 2]


@pytest.mark.device
@pytest.mark.parametrize("hidden", [256, 512])
@pytest.mark.parametrize("mode", ["normal", "fast"])
def test_rfd3_pair_ws_lut2_parity_and_bench(hidden, mode):
    import ttnn

    from tt_bio import pair_swiglu_ws as WS
    from tt_bio.tenstorrent import get_device, is_wormhole, lofi_allowed

    dev = get_device()
    torch.manual_seed(42)
    c_z = 128
    # Full RFD3 token-pair shape is [1, 685, 704, 128] (mt=15070 row tiles, aligned per batch element).
    x_t = torch.randn(1, 685, 704, c_z, dtype=torch.bfloat16) * 0.5
    w1_t = torch.randn(c_z, hidden, dtype=torch.bfloat16) * (c_z ** -0.5)
    w2_t = torch.randn(c_z, hidden, dtype=torch.bfloat16) * (c_z ** -0.5)
    w3_t = torch.randn(hidden, c_z, dtype=torch.bfloat16) * (hidden ** -0.5)
    g_t = torch.ones(1, 1, 1, c_z, dtype=torch.bfloat16) + 0.1 * torch.randn(1, 1, 1, c_z, dtype=torch.bfloat16)

    w12_t = torch.cat([w1_t, w2_t], dim=1).contiguous()
    wdt = ttnn.bfloat8_b if mode == "fast" else ttnn.bfloat16
    fid = (
        ttnn.MathFidelity.LoFi
        if mode == "fast" and lofi_allowed()
        else ttnn.MathFidelity.HiFi2
        if mode == "fast"
        else ttnn.MathFidelity.HiFi4
    )

    x_src = ttnn.from_torch(x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w12 = ttnn.from_torch(w12_t, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev)
    w3 = ttnn.from_torch(w3_t, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev)
    gamma = ttnn.from_torch(g_t.reshape(1, c_z).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    assert WS.eligible(x_src, w12, w3, ln=(gamma, None), resid=x_src)

    x2 = ttnn.clone(x_src)
    WS.pair_swiglu(x2, w12, w3, fid, silu_poly=2, ln=(gamma, None, 1e-6), resid=x2, pack_silu=True)
    x3 = ttnn.clone(x_src)
    WS.pair_swiglu(x3, w12, w3, fid, silu_poly=3, ln=(gamma, None, 1e-6), resid=x3, pack_silu=True)
    out2 = ttnn.to_torch(x2)
    out3 = ttnn.to_torch(x3)
    ttnn.deallocate(x2)
    ttnn.deallocate(x3)

    pcc = _pcc(out3, out2)
    rrms = _rel_rms(out3, out2)
    mabs = float((out3.float() - out2.float()).abs().max())

    ms_p2_ps1 = _bench_ms(dev, WS, x_src, w12, w3, gamma, fid, 2, True)
    ms_p3_ps1 = _bench_ms(dev, WS, x_src, w12, w3, gamma, fid, 3, True)
    ms_p3_ps0 = _bench_ms(dev, WS, x_src, w12, w3, gamma, fid, 3, False)

    arch = "wh" if is_wormhole() else "bh"
    print(
        f"pwlut arch={arch} mode={mode} h={hidden} fid={fid.name} "
        f"pcc={pcc:.6f} rel_rms={rrms:.6f} max_abs={mabs:.5f} "
        f"poly2_ps1={ms_p2_ps1:.3f}ms lut2_ps1={ms_p3_ps1:.3f}ms lut2_ps0={ms_p3_ps0:.3f}ms "
        f"delta={(ms_p3_ps1 - ms_p2_ps1):.3f}ms ({100.0 * (ms_p3_ps1 - ms_p2_ps1) / ms_p2_ps1:+.1f}%)"
    )

    ttnn.deallocate(x_src)
    ttnn.deallocate(w12)
    ttnn.deallocate(w3)
    ttnn.deallocate(gamma)

    assert pcc > 0.9999, f"pcc too low: {pcc}"
    assert rrms < 0.01, f"rel_rms too high: {rrms}"
    assert env_flag("RFD3_PAIR_WS_LUT2", True) in (True, False)
