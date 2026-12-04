"""Regression guard: OuterProductMean._small_depth adds residual in-place into z.

At 1536 tokens (c_z=384), each pair tensor is 1.69 GiB (144 MiB/bank). On single-sequence
folds (OpenDDE size-ladder rung 1536), OuterProductMean takes the _small_depth path; an
out-of-place ttnn.add(residual, z) held three 1.69 GiB pair tensors simultaneously and
failed DRAM allocation by 0.6 MiB/bank at trunk 1/10. Adding in-place into the freshly
allocated `z` via ttnn.add_(z, residual) eliminates the third copy without mutating
`residual` and stays bit-exact (addition is commutative). CPU only.
"""
from __future__ import annotations

from types import SimpleNamespace

import tt_bio.tenstorrent as T


class _FakeTensor:
    def __init__(self, name: str, shape=(1, 16, 16, 32), dtype="bf16"):
        self.name = name
        self.shape = shape
        self.dtype = dtype


def _make_opm():
    opm = object.__new__(T.OuterProductMean)
    opm.compute_kernel_config = None
    opm.scale_bias = False
    opm.norm_weight = None
    opm.norm_bias = None
    opm.a_weight = None
    opm.b_weight = None
    opm.a_bias = None
    opm.b_bias = None
    opm.o_weight = None
    opm.o_bias = None
    opm._o_folded = {}
    return opm


def test_small_depth_residual_uses_inplace_add_into_fresh_z(monkeypatch):
    opm = _make_opm()
    z_fresh = _FakeTensor("z_fresh", (1, 64, 64, 384), "bf16")
    residual = _FakeTensor("residual", (1, 64, 64, 384), "bf16")
    calls = []

    monkeypatch.setattr(T, "_opm_small_depth_takes", lambda *_a, **_kw: True)
    monkeypatch.setattr(opm, "_small_depth", lambda a, b, n_msa: z_fresh)
    monkeypatch.setattr(T.ttnn, "add_", lambda a, b: (calls.append(("add_", a.name, b.name)), a)[1])
    monkeypatch.setattr(T.ttnn, "add", lambda a, b: (calls.append(("add", a.name, b.name)), _FakeTensor("sum"))[1])
    monkeypatch.setattr(T.ttnn, "reshape", lambda x, shape: _FakeTensor(x.name, shape, x.dtype))
    monkeypatch.setattr(T.ttnn, "layer_norm", lambda x, **_kw: x)
    monkeypatch.setattr(T.ttnn, "linear", lambda x, *_a, **_kw: _FakeTensor("ab", (1, 64, 32), "bf16"))
    monkeypatch.setattr(T.ttnn, "deallocate", lambda _x: None)

    x = _FakeTensor("x", (1, 1, 64, 128), "bf16")
    out = opm(x, residual=residual)
    assert out is z_fresh
    assert calls == [("add_", "z_fresh", "residual")]


def test_small_depth_residual_falls_back_on_dtype_mismatch(monkeypatch):
    opm = _make_opm()
    z_fresh = _FakeTensor("z_fresh", (1, 64, 64, 384), "bf16")
    residual = _FakeTensor("residual", (1, 64, 64, 384), "fp32")
    calls = []

    monkeypatch.setattr(T, "_opm_small_depth_takes", lambda *_a, **_kw: True)
    monkeypatch.setattr(opm, "_small_depth", lambda a, b, n_msa: z_fresh)
    monkeypatch.setattr(T.ttnn, "add_", lambda a, b: (calls.append(("add_", a.name, b.name)), a)[1])
    monkeypatch.setattr(T.ttnn, "add", lambda a, b: (calls.append(("add", a.name, b.name)), _FakeTensor("sum"))[1])
    monkeypatch.setattr(T.ttnn, "reshape", lambda x, shape: _FakeTensor(x.name, shape, x.dtype))
    monkeypatch.setattr(T.ttnn, "layer_norm", lambda x, **_kw: x)
    monkeypatch.setattr(T.ttnn, "linear", lambda x, *_a, **_kw: _FakeTensor("ab", (1, 64, 32), "bf16"))
    monkeypatch.setattr(T.ttnn, "deallocate", lambda _x: None)

    x = _FakeTensor("x", (1, 1, 64, 128), "bf16")
    out = opm(x, residual=residual)
    assert out.name == "sum"
    assert calls == [("add", "residual", "z_fresh")]
