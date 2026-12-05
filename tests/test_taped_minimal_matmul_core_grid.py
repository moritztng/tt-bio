"""Regression test: `_v_matmul` must not inject `core_grid` into `ttnn.experimental.minimal_matmul`.

Commit 9f2e37348 dropped `shipped is ttnn.matmul` from `_v_matmul`, causing `_mm_layout.plan` to
inject `core_grid` into positional `minimal_matmul` calls that omit `config` (such as
`TriangleMultiplication._in_proj_matmul` with `bias_tensor` when `MM_LAYOUT=True`), crashing
BindCraft 2 on trajectory 1 with `TypeError: minimal_matmul(): incompatible function arguments`.
"""

import ttnn
from tt_bio import autograd as ag
from tt_bio import mm_layout
from tt_bio import pair_mm
from tt_bio import taped_ttnn


class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape
        self.dtype = ttnn.bfloat16
        self.layout = ttnn.TILE_LAYOUT

    def storage_type(self):
        return None


def _setup(monkeypatch):
    monkeypatch.setattr(mm_layout, "MM_LAYOUT", True)
    monkeypatch.setattr(mm_layout, "_dram_interleaved", lambda t: True)
    monkeypatch.setattr(mm_layout, "_device_grid", lambda: (13, 10))
    monkeypatch.setattr(pair_mm, "matmul", lambda *a, **k: None)


def test_taped_minimal_matmul_positional_does_not_receive_core_grid(monkeypatch):
    _setup(monkeypatch)
    seen = {}

    def fake_minimal_matmul(*args, **kwargs):
        seen["kwargs"] = dict(kwargs)
        assert "core_grid" not in kwargs, f"minimal_matmul got core_grid: {kwargs}"
        return _FakeTensor((1, 224, 224, 512))

    x = ag.Tensor(_FakeTensor((1, 224, 224, 128)), requires_grad=True)
    w = ag.Tensor(_FakeTensor((128, 512)), requires_grad=True)
    b = ag.Tensor(_FakeTensor((512,)), requires_grad=True)

    with ag.tape():
        out = taped_ttnn._v_matmul(
            fake_minimal_matmul,
            (x, w),
            {"bias_tensor": b, "dtype": ttnn.bfloat16},
        )
    assert out is not None
    assert "core_grid" not in seen["kwargs"]
    assert "bias_tensor" in seen["kwargs"]


def test_taped_matmul_batched_still_receives_core_grid(monkeypatch):
    _setup(monkeypatch)
    seen = {}

    def fake_matmul(*args, **kwargs):
        seen["kwargs"] = dict(kwargs)
        return _FakeTensor((128, 224, 224))

    monkeypatch.setattr(ttnn, "matmul", fake_matmul)
    a = ag.Tensor(_FakeTensor((128, 224, 224)), requires_grad=True)
    b = ag.Tensor(_FakeTensor((128, 224, 224)), requires_grad=True)

    with ag.tape():
        out = taped_ttnn._v_matmul(fake_matmul, (a, b), {"dtype": ttnn.bfloat16})
    assert out is not None
    cg = seen["kwargs"].get("core_grid"); assert cg is not None and (cg.x, cg.y) == (8, 8)
