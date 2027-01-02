"""`AtomTransformer._adf_weights` hands out live tensors after `settle_shape_keyed` moved the weights."""
import pytest
import torch

T = pytest.importorskip("tt_bio.tenstorrent")
P = pytest.importorskip("tt_bio.protenix")


class FakeTensor:
    """A device tensor: `deallocate` kills it, `.cpu().to(dev)` makes a new live one."""

    def __init__(self, *_, **__):
        self.live = True

    def device(self):
        return None

    def cpu(self):
        return self

    def to(self, dev):
        return FakeTensor()


@pytest.mark.parametrize("dtype", ["bfloat16", "bfloat8_b"])
def test_a_second_fold_gets_live_tensors(monkeypatch, dtype):
    monkeypatch.setattr(T.ttnn, "Tensor", FakeTensor)
    monkeypatch.setattr(T.ttnn, "from_torch", FakeTensor)
    monkeypatch.setattr(T.ttnn, "deallocate", lambda t: setattr(t, "live", False))
    monkeypatch.setattr(P, "get_device", lambda: None)
    monkeypatch.setattr(T, "_trace_region_size", 0)
    monkeypatch.setattr(T, "_LAZY_WEIGHTS", [])
    monkeypatch.setattr(T, "_TRIMULS", T.weakref.WeakSet())
    monkeypatch.setattr(T, "_KVW_MODULES", T.weakref.WeakSet())
    monkeypatch.setattr(T, "_ZERO_MASKS", {})
    monkeypatch.setattr(T, "CAPTURING", [0])

    at = object.__new__(P.AtomTransformer)
    apb, ctb = at._prefixes(0)
    w = {apb + f"attention.linear_{n}.weight": torch.zeros(128, 128) for n in "qkvgo"}
    w[apb + "attention.linear_q.bias"] = torch.zeros(128)
    w[ctb + "linear_nobias_a1.weight"] = w[ctb + "linear_nobias_a2.weight"] = torch.zeros(256, 128)
    w[ctb + "linear_nobias_b.weight"] = torch.zeros(128, 256)
    at.__dict__.update(_w=w, device=None, dtype=T.ttnn.bfloat16)
    w_dt = getattr(T.ttnn, dtype)

    first = at._adf_weights(0, w_dt)
    assert T.settle_shape_keyed()
    second = at._adf_weights(0, w_dt)
    assert set(second) == {"w_qkvg", "qb_rep", "w12", "wo", "wb2a"}
    assert all(t.live for t in second.values())
    assert second["w_qkvg"] is not first["w_qkvg"]   # the fused path's own copies moved down too

    monkeypatch.setattr(T, "CAPTURING", [1])          # nothing uploads inside a trace capture
    assert at._adf_weights(0, w_dt).keys() == second.keys()
    at.__dict__.pop("_adf_w")
    assert at._adf_weights(0, w_dt) is None
