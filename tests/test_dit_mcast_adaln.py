"""Card-free unit tests for `sdpa_generic._mcast_pack` (dit_mask_mcast) and `adaln_m5` (dit_adaln_m5)."""
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from tt_bio import adaln_m5 as AM  # noqa: E402
from tt_bio import sdpa_generic as SG  # noqa: E402


class _FakeDev:
    """Simulated Blackhole 11x10 logical -> physical core map with an optional harvested column gap."""

    def __init__(self, skip_x=(8,)):
        self.phys_x = [x for x in range(1, 14) if x not in skip_x]
        self.phys_y = list(range(2, 12))

    def worker_core_from_logical_core(self, coord):
        return SimpleNamespace(x=self.phys_x[coord.x], y=self.phys_y[coord.y])


@pytest.mark.parametrize("Q", [4, 8, 16])
def test_mcast_pack_covers_all_spans_exclusively(Q):
    _, boxes = SG.box_split(5, 16, Q, 110)
    dev = _FakeDev(skip_x=(8,))
    res = SG._mcast_pack(boxes, 11, 10, dev)
    assert res is not None
    placed, info = res
    non_none = [b for b in placed if b is not None]
    assert sorted(non_none) == sorted(boxes)
    phys = {i: dev.worker_core_from_logical_core(ttnn.CoreCoord(i % 11, i // 11)) for i in range(110)}
    injectors = [i for i, v in info.items() if v[0]]
    receivers = [i for i, v in info.items() if not v[0]]
    assert len(injectors) == len(boxes) // 5
    assert len(receivers) == 4 * len(injectors)
    for ci in injectors:
        _, rx0, ry0, rx1, ry1, nd = info[ci]
        assert nd == 4
        inside = {j for j, c in phys.items() if rx0 <= c.x <= rx1 and ry0 <= c.y <= ry1}
        assert len(inside) == 4
        assert ci not in inside
        inj_c = phys[ci]
        for j in inside:
            assert info[j] == (False, inj_c.x, inj_c.y, 0, 0, 0)


def test_mcast_pack_declines_non_exclusive_physical_layout():
    class _ScrambledDev:
        def worker_core_from_logical_core(self, coord):
            # Interleaves logical x=0,1,2,3,4 so receivers' bbox contains another logical core
            return SimpleNamespace(x=(coord.x * 2) % 11 + 1, y=coord.y + 2)

    _, boxes = SG.box_split(5, 16, 8, 110)
    assert SG._mcast_pack(boxes, 11, 10, _ScrambledDev()) is None


def test_adaln_m5_pack_strips_bh_grid():
    dev = _FakeDev(skip_x=(8,))
    strips = AM._pack_strips(5, 11, 10, dev)
    assert len(strips) == 22
    seen = [ci for slot, _, _ in strips for ci in slot]
    assert len(seen) == 110 and len(set(seen)) == 110


def test_adaln_m5_win_validation():
    class _FakeTensor:
        def __init__(self, shape, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, sharded=False):
            self.shape = shape
            self.dtype = dtype
            self.layout = layout
            self._sharded = sharded

        def is_sharded(self):
            return self._sharded

    t = _FakeTensor((1, 1024, 48 * 768))
    assert AM._win((t, 768, 768, None), 1024, 768) == (48 * 24, 32, 24)
    assert AM._win((t, 16, 768, None), 1024, 768) is None  # unaligned offset
    assert AM._win((t, 0, 512, None), 1024, 768) is None   # width mismatch
    assert AM._win((_FakeTensor((1, 1024, 768), dtype=ttnn.bfloat16), 0, 768, None), 1024, 768) is None
    assert AM._win((_FakeTensor((1, 1024, 768), sharded=True), 0, 768, None), 1024, 768) is None


def test_sdpa_cache_key_distinguishes_mcast_and_preload(monkeypatch):
    built = []
    monkeypatch.setattr(SG, "_CACHE", {})
    monkeypatch.setattr(SG, "build", lambda *a, **k: built.append((k.get("mask_mcast"), k.get("mask_preload")))
                        or {"addrs": (0,) * 5, "pd": None})
    monkeypatch.setattr(SG.ttnn, "generic_op", lambda *a, **k: None)
    t = SimpleNamespace(padded_shape=(5, 1, 512, 4096), dtype="BFLOAT16",
                        buffer_address=lambda: 0, memory_config=lambda: SimpleNamespace(buffer_type="DRAM"))
    for kw in ({}, {"mask_mcast": True}, {"mask_preload": "kernel"}, {"mask_preload": True}, {"mask_mcast": True}):
        SG.sdpa(None, t, t, t, t, t, 128, 256, (11, 10), (1, 0, 1, 0), 0.14, **kw)
    assert len(built) == 4
