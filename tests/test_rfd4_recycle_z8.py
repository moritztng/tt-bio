"""`trunk.RECYCLE_Z8`: the pair recycle's projection reads the bfloat8_b norm output as it is.

Card-free, on stub tensors that count their frees: the projection gets the norm output itself (no bfloat16 copy),
a projection that declines falls back to the copy and the linear, and every temporary is freed once.
"""
import types

import pytest
import ttnn

import tt_bio.rfd4.trunk as T


class _Tensor:
    def __init__(self, name, dtype):
        self.name, self.dtype, self.freed = name, dtype, 0


def _run(monkeypatch, recycle_z8, mm_serves=True, h_dtype=ttnn.bfloat8_b):
    made, read = [], []

    def new(name, dtype=ttnn.bfloat16):
        made.append(_Tensor(name, dtype))
        return made[-1]

    def free(t):
        t.freed += 1

    def mm(x, w, ckc, dtype, x8=False):
        assert not x.freed and (x.dtype == ttnn.bfloat16 or x8)
        read.append(("mm", x.name))
        return new("p") if mm_serves else None

    def lin(x, w, dtype):
        assert not x.freed and x.dtype == ttnn.bfloat16
        read.append(("lin", x.name))
        return new("p")

    monkeypatch.setattr(T, "RECYCLE_Z8", recycle_z8)
    monkeypatch.setattr(T, "lever", lambda name: name == "tok_recycle_mm")
    monkeypatch.setattr(T.ops, "taping", lambda: False)
    monkeypatch.setattr(T, "_rms", lambda x, w, ckc: new("h", h_dtype))
    monkeypatch.setattr(T, "_as", lambda x, dtype: x if x.dtype == dtype else new("hb", dtype))
    monkeypatch.setattr(T, "_pair_proj_minimal_matmul", mm)
    monkeypatch.setattr(T.ttnn, "deallocate", free)
    monkeypatch.setattr(T.ttnn, "add", lambda a, b, dtype=None: new("out", dtype))

    tr = object.__new__(T.Trunk)
    tr.dtype, tr.compute_kernel_config, tr._lin = ttnn.bfloat16, types.SimpleNamespace(), lin
    tr.z_proj, tr.z_fused = object(), None   # the one-program recycle stays off
    init, prev = _Tensor("init", ttnn.bfloat8_b), _Tensor("prev", ttnn.bfloat8_b)
    out = tr._recycle(init, prev, None, None, ttnn.bfloat8_b)
    assert out.name == "out" and not (out.freed or init.freed or prev.freed)
    assert all(t.freed == 1 for t in made if t is not out), [(t.name, t.freed) for t in made]
    return read


@pytest.mark.parametrize("recycle_z8, mm_serves, h_dtype, read", [
    (True, True, ttnn.bfloat8_b, [("mm", "h")]),
    (False, True, ttnn.bfloat8_b, [("mm", "hb")]),
    (True, False, ttnn.bfloat8_b, [("mm", "h"), ("mm", "hb"), ("lin", "hb")]),
    (True, True, ttnn.float32, [("mm", "hb")]),
    (True, True, ttnn.bfloat16, [("mm", "h")]),
])
def test_recycle_projection_reads(monkeypatch, recycle_z8, mm_serves, h_dtype, read):
    assert _run(monkeypatch, recycle_z8, mm_serves, h_dtype) == read
