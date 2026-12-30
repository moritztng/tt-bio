"""Unit and Blackhole device parity tests for chunked-S + chunked-K `opm_fused`."""
from __future__ import annotations

import pytest
import torch

from tt_bio import boltz2, opm_fused as OF, tenstorrent as T


def test_opm_fused_chunked_lever_and_l1_budget(monkeypatch):
    """`opm_fused_chunked` is not a shared default; Boltz-2 takes it in its graded Blackhole normal preset only."""
    assert "opm_fused_chunked" in T.LEVERS
    assert "opm_fused_chunked" in T.UNGRADED_LEVERS
    assert "opm_fused_chunked" not in T.NORMAL_LEVERS
    assert "opm_fused_chunked" not in T.FAST_LEVERS
    assert "opm_fused_chunked" in boltz2.BH_LEVERS_NORMAL
    assert "opm_fused_chunked" not in boltz2.BH_LEVERS_FAST

    for kt in (4, 8, 12, 14, 16):
        for has_resid in (False, True):
            cfg = OF._pick_chunked_cfg(kt, has_resid)
            assert cfg is not None, f"no chunked cfg for kt={kt}, has_resid={has_resid}"
            assert OF._chunked_l1_bytes(*cfg, kt, has_resid) <= OF._L1_BUDGET

    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    assert OF._l1_budget() == OF._WH_L1_BUDGET
    assert OF.eligible_chunked(None, None, None, None, None, 512, 512, 448) == "nodev"
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    assert OF._l1_budget() == OF._L1_BUDGET
    assert OF.eligible_chunked(None, None, None, None, None, 512, 512, 448) == "nodev"

    class _Dummy:
        def device(self):
            return object()

    assert OF.eligible_chunked(_Dummy(), None, None, None, None, 507, 507, 448) == "align"


def test_opm_fused_chunked_wh_st_cap(monkeypatch):
    """WH caps `opm_fused_chunked` at st <= 128 (S <= 4096); BH stays uncapped."""
    import types

    fake_ttnn = types.SimpleNamespace(
        bfloat16="bf16",
        TILE_LAYOUT="tile",
        DRAM_MEMORY_CONFIG="dram",
    )
    monkeypatch.setitem(OF.__dict__, "ttnn", fake_ttnn)

    class _FakeTensor:
        def __init__(self, padded_shape):
            self.padded_shape = padded_shape
            self.shape = padded_shape
            self.dtype = fake_ttnn.bfloat16
            self.layout = fake_ttnn.TILE_LAYOUT

        def device(self):
            return object()

        def memory_config(self):
            return fake_ttnn.DRAM_MEMORY_CONFIG

    def _check(st):
        I, J, c_z = 512, 512, 128
        a = _FakeTensor((I, 32, st * 32))
        b = _FakeTensor((J * 32, st * 32))
        w = _FakeTensor((1024, c_z))
        bias = _FakeTensor((32, c_z))
        return OF.eligible_chunked(a, b, w, bias, None, I, J, c_z)

    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    assert _check(128) is None
    assert _check(129) == "wh_st"
    assert _check(311) == "wh_st"

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    assert _check(128) is None
    assert _check(129) is None
    assert _check(311) is None


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = af.norm() * bf.norm()
    return float((af @ bf) / denom) if denom > 0 else 1.0


def _ref_opm_f64(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, bias: torch.Tensor,
                 z_in: torch.Tensor | None) -> torch.Tensor:
    """Float64 reference matching `opm_fused`:
    a: [I, 32, S], b: [J*32, S] (in (j, d) row order), w: [1024, c_z], bias: [c_z], z_in: [1, I, J, c_z].
    """
    I, C, S = a.shape
    J = b.shape[0] // 32
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64).reshape(J, 32, S)
    # O[i, j, c, d] = sum_s a[i, c, s] * b[j, d, s]
    O = torch.einsum("ics,jds->ijcd", a64, b64).reshape(I, J, C * 32)
    out = O @ w.to(torch.float64) + bias.to(torch.float64)
    if z_in is not None:
        out = out + z_in[0].to(torch.float64)
    return out.unsqueeze(0)


@pytest.mark.parametrize(
    "I,J,S,c_z,has_resid,in_place",
    [
        # Tail ib_cnt == 0 cores + odd ST (SB=2 tail cs=1) + W_RESIDENT (kt=4)
        (64, 64, 160, 128, False, False),
        (64, 64, 160, 128, True, True),
        # Mol-1 shapes (kt=14, chunked-K + chunked-S)
        (512, 512, 1024, 448, False, False),
        (512, 512, 1024, 448, True, True),
        (512, 512, 4096, 448, True, False),
        # OpenFold3 deep-MSA shape (kt=4, W_RESIDENT + chunked-S, odd ST=106 -> even, plus 311 -> odd)
        (512, 512, 3392, 128, False, False),
        (512, 512, 3392, 128, True, True),
    ],
)
def test_opm_fused_chunked_device_parity(I, J, S, c_z, has_resid, in_place):
    import ttnn

    dev = T.get_device()
    if T.is_wormhole():
        pytest.skip("opm_fused_chunked is Blackhole-only")

    g = torch.Generator().manual_seed(1234 + I + S + c_z + int(has_resid))
    # Scale inputs realistically (after 1/S mean scaling on `a`)
    a_h = (torch.randn((I, 32, S), generator=g, dtype=torch.bfloat16) * (0.25 / (S ** 0.5))).to(torch.bfloat16)
    b_h = (torch.randn((J * 32, S), generator=g, dtype=torch.bfloat16) * 0.25).to(torch.bfloat16)
    w_h = (torch.randn((1024, c_z), generator=g, dtype=torch.bfloat16) * 0.05).to(torch.bfloat16)
    bias_h = (torch.randn((c_z,), generator=g, dtype=torch.bfloat16) * 0.05).to(torch.bfloat16)
    bias_rep_h = bias_h.unsqueeze(0).expand(32, c_z).contiguous()
    z_in_h = (torch.randn((1, I, J, c_z), generator=g, dtype=torch.bfloat16) * 0.5).to(torch.bfloat16) if has_resid else None

    ref = _ref_opm_f64(a_h, b_h, w_h, bias_h, z_in_h)

    to_dev = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                       memory_config=ttnn.DRAM_MEMORY_CONFIG)
    a_d = to_dev(a_h)
    b_d = to_dev(b_h)
    w_d = to_dev(w_h)
    bias_d = to_dev(bias_rep_h)
    z_in_d = to_dev(z_in_h) if z_in_h is not None else None

    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )

    # Confirm resident path rejects these shapes and chunked path runs
    assert OF.eligible(a_d, b_d, w_d, bias_d, z_in_d, I, J, c_z) == "l1" or S <= 288
    before = OF.CHUNKED_STATS[0]
    out_d = OF.run(a_d, b_d, w_d, bias_d, z_in_d, I, J, c_z,
                   compute_kernel_config=ckc, in_place=in_place, allow_chunked=True)
    assert out_d is not None
    if OF.eligible(a_d, b_d, w_d, bias_d, z_in_d, I, J, c_z) is not None:
        assert OF.CHUNKED_STATS[0] == before + 1

    out_h = ttnn.to_torch(out_d).to(torch.float64)
    pcc = _pcc(out_h, ref)
    max_abs = float((out_h - ref).abs().max())
    rel_rms = float((out_h - ref).norm() / ref.norm())

    for t in (a_d, b_d, w_d, bias_d, out_d):
        ttnn.deallocate(t)
    if z_in_d is not None and not in_place:
        ttnn.deallocate(z_in_d)

    assert pcc >= 0.9998, f"low PCC={pcc:.6f} max_abs={max_abs:.4g} rel_rms={rel_rms:.4g}"
    assert rel_rms < 0.01, f"high rel_rms={rel_rms:.4g} max_abs={max_abs:.4g} pcc={pcc:.6f}"
