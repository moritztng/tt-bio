"""`_sdpa32_chunks` gives the Blackhole pairformer APB a 64-row q chunk, unboxed, and nobody else.

Same k chunk as the default plan, so the softmax sees the same blocks and the output is bit-exact;
the q chunk only changes how the rows spread over the cores. Card-free: the device is a stub.

Run: python3 -m pytest tests/test_sdpa32_chunks_apb.py
"""
import pytest
import ttnn

from tt_bio import tenstorrent as T


@pytest.fixture(autouse=True)
def _q64_on():
    """The plan is lever-gated (`apb_q64`), so the test turns it on explicitly."""
    with T.levers(T._LEVERS | {"apb_q64"}):
        yield


class _Dev:
    def __init__(self, arch, x=13, y=10):
        self._arch, self._g = arch, ttnn.CoreCoord(x, y)

    def arch(self):
        return self._arch

    def compute_with_storage_grid_size(self):
        return self._g


BH = ttnn.Arch.BLACKHOLE
WH = ttnn.Arch.WORMHOLE_B0


@pytest.mark.parametrize("n", [256, 512, 768])
def test_blackhole_apb_takes_q64_unboxed(n):
    dev = _Dev(BH)
    q, k, grid, boxes = T._sdpa32_chunks(dev, 1, 16, n, apb_bf16=True)
    assert (q, grid, boxes) == (64, (13, 10), None)
    assert k == T._sdpa32_chunks(dev, 1, 16, n)[1] == 256


@pytest.mark.parametrize("arch,n,apb", [
    (BH, 512, False),   # the DiT and every other caller keep their plan
    (BH, 1024, True),   # past 768 the default plan already fills the grid
    (BH, 384, True),    # 128-wide chunk axis: not the 256 case the q64 plan was measured on
    (WH, 512, True),    # Wormhole's k chunk rule is its own
])
def test_other_callers_keep_the_default_plan(arch, n, apb):
    dev = _Dev(arch, 8, 8)
    assert T._sdpa32_chunks(dev, 1, 16, n, apb_bf16=apb) == T._sdpa32_chunks(dev, 1, 16, n)
