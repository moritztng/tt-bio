"""Parity and microbenchmark for addcmul_at with bfp8 x/z (used by RFD3_DIT_SHOIST_B8) and _hoist_1d_pc."""

from __future__ import annotations

import os
import time
from unittest.mock import patch

import pytest
import torch
import ttnn

from tt_bio import addcmul_at as _aca
from tt_bio.rfd3 import model as _m
from tt_bio.rfd3.model import _hoist_1d_pc
from tt_bio.tenstorrent import get_device, is_wormhole


def test_dit_shoist_b8_arch_gate_cpu():
    # Legacy b8 gate with the asymmetric hoist pinned off (asym is covered below).
    with patch.dict(os.environ, {}, clear=False), patch.object(_m, "_DIT_SHOIST_ASYM", False):
        os.environ.pop("RFD3_DIT_SHOIST_B8", None)
        with patch.object(_m, "_DIT_SHOIST_B8_ENV", None), patch.object(_m, "_DIT_SHOIST_DEF", False):
            with patch.object(_m, "is_wormhole", return_value=True):
                assert _m._dit_shoist_b8_on() is True
                assert _m._dit_shoist_defer_sig_on() is True
            with patch.object(_m, "is_wormhole", return_value=False):
                assert _m._dit_shoist_b8_on() is False
                assert _m._dit_shoist_defer_sig_on() is False
        with patch.object(_m, "_DIT_SHOIST_B8_ENV", True), patch.object(_m, "_DIT_SHOIST_DEF", False):
            with patch.object(_m, "is_wormhole", return_value=False):
                assert _m._dit_shoist_b8_on() is True
                assert _m._dit_shoist_defer_sig_on() is True
        with patch.object(_m, "_DIT_SHOIST_B8_ENV", False), patch.object(_m, "_DIT_SHOIST_DEF", False):
            with patch.object(_m, "is_wormhole", return_value=True):
                assert _m._dit_shoist_b8_on() is False
                assert _m._dit_shoist_defer_sig_on() is False


def test_dit_shoist_asym_arch_gate_cpu():
    # shasym: default-on on Blackhole only; forces b8 + deferred sigmoid on g, keeps fused sigmoid on sc.
    with patch.object(_m, "_DIT_SHOIST_ASYM", None), patch.object(_m, "_DIT_SHOIST_B8_ENV", None), \
            patch.object(_m, "_DIT_SHOIST_DEF", False):
        with patch.object(_m, "is_wormhole", return_value=False):
            assert _m._dit_shoist_asym_on() is True
            assert _m._dit_shoist_b8_on() is True
            assert _m._dit_shoist_defer_sig_on() is True
            assert _m._dit_shoist_defer_sig_sc_on() is False
        with patch.object(_m, "is_wormhole", return_value=True):
            assert _m._dit_shoist_asym_on() is False
            assert _m._dit_shoist_defer_sig_sc_on() is True
    with patch.object(_m, "_DIT_SHOIST_ASYM", False), patch.object(_m, "_DIT_SHOIST_B8_ENV", None), \
            patch.object(_m, "_DIT_SHOIST_DEF", False), patch.object(_m, "is_wormhole", return_value=False):
        assert _m._dit_shoist_asym_on() is False
        assert _m._dit_shoist_b8_on() is False

def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    d = float(af.norm() * bf.norm())
    return float((af @ bf) / d) if d > 0 else 1.0


def _bench_us(dev, fn, warm=4, reps=20):
    for _ in range(warm):
        out = fn()
        ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(dev)
        ts.append((time.perf_counter() - t0) * 1e6)
        ttnn.deallocate(out)
    ts.sort()
    return ts[len(ts) // 2]


@pytest.mark.device
def test_addcmul_at_bfp8_parity_and_bench():
    dev = get_device()
    torch.manual_seed(7)
    m, w, n_win = 704, 768, 36
    nw = w * n_win
    off = 5 * w

    sb_t = (torch.randn(1, m, nw) * 0.2).to(torch.bfloat16)
    sc_t = (torch.randn(1, m, nw) * 0.8).to(torch.bfloat16)
    q_t = (torch.randn(1, m, w) * 0.5).to(torch.bfloat16)
    y_t = (torch.randn(1, m, w) * 0.5).to(torch.bfloat16)

    sb16 = ttnn.from_torch(sb_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    sc16 = ttnn.from_torch(sc_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    sb8 = ttnn.from_torch(sb_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    sc8 = ttnn.from_torch(sc_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    q16 = ttnn.from_torch(q_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    y16 = ttnn.from_torch(y_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    # Case 1: adaln (x=sb, y=an, z=sc) sig_z=False and sig_z=True
    ref_adaln = sb_t[..., off:off + w].float() + y_t.float() * sc_t[..., off:off + w].float()
    ref_adaln_s = sb_t[..., off:off + w].float() + y_t.float() * torch.sigmoid(sc_t[..., off:off + w].float())

    o16 = _aca.addcmul_at(sb16, y16, sc16, w, x_off=off, z_off=off, sig_z=False)
    o8 = _aca.addcmul_at(sb8, y16, sc8, w, x_off=off, z_off=off, sig_z=False)
    o16s = _aca.addcmul_at(sb16, y16, sc16, w, x_off=off, z_off=off, sig_z=True)
    o8s = _aca.addcmul_at(sb8, y16, sc8, w, x_off=off, z_off=off, sig_z=True)
    assert o8 is not None and o8s is not None, "addcmul_at declined bfp8 x/z"

    p_adaln = _pcc(ttnn.to_torch(o8), ref_adaln)
    p_adaln_s = _pcc(ttnn.to_torch(o8s), ref_adaln_s)
    m_adaln_s = float((ttnn.to_torch(o8s).float() - ttnn.to_torch(o16s).float()).abs().max())

    # Case 2: resid (x=q16, y=upd, z=sc8) sig_z=True
    ref_res_s = q_t.float() + y_t.float() * torch.sigmoid(sc_t[..., off:off + w].float())
    r16s = _aca.addcmul_at(q16, y16, sc16, w, z_off=off, sig_z=True)
    r8s = _aca.addcmul_at(q16, y16, sc8, w, z_off=off, sig_z=True)
    assert r8s is not None, "addcmul_at declined bf16 x + bfp8 z"
    p_res_s = _pcc(ttnn.to_torch(r8s), ref_res_s)

    for t in (o16, o8, o16s, o8s, r16s, r8s):
        ttnn.deallocate(t)

    u_a16 = _bench_us(dev, lambda: _aca.addcmul_at(sb16, y16, sc16, w, x_off=off, z_off=off, sig_z=False))
    u_a16s = _bench_us(dev, lambda: _aca.addcmul_at(sb16, y16, sc16, w, x_off=off, z_off=off, sig_z=True))
    u_a8s = _bench_us(dev, lambda: _aca.addcmul_at(sb8, y16, sc8, w, x_off=off, z_off=off, sig_z=True))
    u_r16 = _bench_us(dev, lambda: _aca.addcmul_at(q16, y16, sc16, w, z_off=off, sig_z=False))
    u_r16s = _bench_us(dev, lambda: _aca.addcmul_at(q16, y16, sc16, w, z_off=off, sig_z=True))
    u_r8s = _bench_us(dev, lambda: _aca.addcmul_at(q16, y16, sc8, w, z_off=off, sig_z=True))

    pc16 = _hoist_1d_pc(dev, 704, 384, 27648, b8=False)
    pc8 = _hoist_1d_pc(dev, 704, 384, 27648, b8=True)
    arch = "wh" if is_wormhole() else "bh"
    print(
        f"shb8 arch={arch} pc16={pc16 is not None} pc8={pc8 is not None} "
        f"adaln_pcc={p_adaln:.6f} adaln_s_pcc={p_adaln_s:.6f} adaln_s_max={m_adaln_s:.4f} "
        f"res_s_pcc={p_res_s:.6f} "
        f"adaln_us=({u_a16:.1f}/{u_a16s:.1f}/{u_a8s:.1f}) "
        f"res_us=({u_r16:.1f}/{u_r16s:.1f}/{u_r8s:.1f})"
    )

    for t in (sb16, sc16, sb8, sc8, q16, y16):
        ttnn.deallocate(t)

    assert p_adaln > 0.9999, f"adaln bfp8 pcc={p_adaln}"
    assert p_adaln_s > 0.9999, f"adaln_s bfp8 pcc={p_adaln_s}"
    assert p_res_s > 0.9999, f"res_s bfp8 pcc={p_res_s}"
