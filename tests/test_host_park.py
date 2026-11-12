"""`host_park` / `host_unpark` hand back the same tile bytes, and only past the offload size.

The Protenix/OpenDDE trunk parks its cycle-invariant z_init and template projections on the host
past 1 GiB and uploads them once per recycling cycle, so the round trip has to be lossless for
every dtype the trunk may hold, including bfloat8_b whose shared exponents a to_torch round trip
would re-quantise.
"""
import os

import pytest
import torch
import ttnn

from tt_bio import tenstorrent as T

pytestmark = pytest.mark.device


@pytest.fixture
def dev():
    # Per test: conftest closes the chip after every test, so a module-scoped handle goes stale.
    return T.get_device()


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32])
def test_a_parked_tensor_comes_back_bit_for_bit(dev, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 96, 96, 64)
    ref = ttnn.to_torch(ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dtype))
    ts = [ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dtype) for _ in range(2)]
    os.environ["TT_BIO_MSA_HOST_OFFLOAD_MIN_BYTES"] = "0"
    try:
        hs = T.host_park(ts)
    finally:
        del os.environ["TT_BIO_MSA_HOST_OFFLOAD_MIN_BYTES"]
    assert not any(t.is_allocated() for t in ts)
    assert all(h.storage_type() != ttnn.StorageType.DEVICE for h in hs)
    for _ in range(2):                                  # every cycle reads the same parked copy
        d = T.host_unpark(hs[1])
        assert d.storage_type() == ttnn.StorageType.DEVICE
        assert torch.equal(ttnn.to_torch(d), ref)
        ttnn.deallocate(d)


def test_below_the_offload_size_nothing_moves(dev):
    t = ttnn.from_torch(torch.randn(1, 64, 64, 32), layout=ttnn.TILE_LAYOUT, device=dev,
                        dtype=ttnn.bfloat16)
    assert T.host_park(t) is t and T.host_unpark(t) is t and t.is_allocated()
    assert T.host_park([]) == []


class _Mod:
    pass


def test_weights_parked_restores_every_path_bit_for_bit(dev):
    """A module's weights leave the chip inside the block and come back bit for bit, a tensor reached by two
    paths returns as one tensor at both, and a tensor shared with `keep` or held in a tuple never moves."""
    up = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt)
    torch.manual_seed(0)
    xs = [torch.randn(1, 64, 96) for _ in range(4)]
    m, keep = _Mod(), _Mod()
    m.w, m.cache = up(xs[0], ttnn.bfloat8_b), {"f": up(xs[1], ttnn.float32)}
    m.alias = [m.w]
    m.shared = keep.shared = up(xs[2])
    m.pair = (up(xs[3]), None)
    ref = {k: ttnn.to_torch(t) for k, t in (("w", m.w), ("f", m.cache["f"]))}
    with T.weights_parked([m], keep=[keep], tag="test") as nbytes:
        assert nbytes > 0
        assert not ttnn.is_tensor_storage_on_device(m.w) and m.alias[0] is m.w
        assert not ttnn.is_tensor_storage_on_device(m.cache["f"])
        assert ttnn.is_tensor_storage_on_device(m.shared) and m.shared.is_allocated()
        assert ttnn.is_tensor_storage_on_device(m.pair[0])
    assert ttnn.is_tensor_storage_on_device(m.w) and m.alias[0] is m.w
    assert torch.equal(ttnn.to_torch(m.w), ref["w"])
    assert torch.equal(ttnn.to_torch(m.cache["f"]), ref["f"])
