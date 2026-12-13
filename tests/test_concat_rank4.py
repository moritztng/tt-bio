"""ttnn.concat below rank 4 must reach the device op as rank 4 at its real axis (tenstorrent._concat_rank4)."""
import pytest
import torch
import ttnn

from tt_bio import tenstorrent as T


class _Part:
    def __init__(self, *shape):
        self.shape = shape


@pytest.mark.parametrize("shape, dim, sent_dim", [
    ((8, 4), 1, 3), ((8, 4), -1, 3), ((8, 4), 0, 2), ((8,), 0, 3), ((2, 8, 4), 1, 2), ((2, 8, 4), -3, 1),
    ((1, 1, 8, 4), 1, 1), ((1, 1, 8, 4), -1, -1), ((1, 2, 3, 8, 4), 2, 2)])
def test_every_call_reaches_the_op_at_rank_4_or_more(monkeypatch, shape, dim, sent_dim):
    seen = {}

    def op(parts, d, **kw):
        seen.update(shapes=[p.shape for p in parts], dim=d, kw=kw)
        return _Part(*parts[0].shape)

    monkeypatch.setattr(T, "_ttnn_concat", op)
    monkeypatch.setattr(ttnn, "unsqueeze_to_4D", lambda t: _Part(*(1,) * (4 - len(t.shape)), *t.shape))
    monkeypatch.setattr(ttnn, "reshape", lambda t, s: _Part(*s))
    out = ttnn.concat([_Part(*shape)] * 3, dim=dim, memory_config="mc")
    assert seen["dim"] == sent_dim and seen["kw"] == {"memory_config": "mc"}
    assert all(len(s) >= 4 and s[-len(shape):] == shape for s in seen["shapes"])
    assert out.shape == shape


def test_the_guard_is_what_ttnn_concat_resolves_to():
    assert ttnn.concat is T._concat_rank4 and T._ttnn_concat is not T._concat_rank4


@pytest.mark.device
@pytest.mark.parametrize("order", [(2, 4), (4, 2)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_rank_2_and_rank_4_dim_1_do_not_share_a_program(order, dtype):
    """The measured pair: [N, U] x3 and [1, 1, N, U] x3, both at dim 1, either order, cold then warm."""
    dev, g = T.get_device(), torch.Generator().manual_seed(0)
    n = 1024 + 32 * (order[0] + (dtype == "bfloat16"))   # a shape no other case has cached
    for rank in order + order:
        xs = [torch.randn(*(1, 1, n, 64)[4 - rank:], generator=g) for _ in range(3)]
        got = ttnn.to_torch(ttnn.concat([ttnn.from_torch(x, dtype=getattr(ttnn, dtype), layout=ttnn.TILE_LAYOUT, device=dev)
                                         for x in xs], dim=1)).double()
        want = torch.cat(xs, dim=1).double()
        assert got.shape == want.shape
        assert float((got - want).norm() / want.norm()) < (1e-6 if dtype == "float32" else 1e-2), (rank, order)
