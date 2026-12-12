"""Unit test: Protenix-v2 `_dit_shoist` caps minimal_matmul `gx` at 8 for grid neutrality.

`ttnn.experimental.minimal_matmul` on `[N, 384] x [384, 36864]` is bit-identical across `gy`
but varies across `gx` (8 vs 10 vs 11), which caused `rg:l1-budget` (`native` vs `8x8`) to
mismatch on Blackhole. Capping `gx = min(COMPUTE_GRID_MAIN[0], 8)` keeps `dit_shoist_mm`
numerics-neutral across every Blackhole and Wormhole part (8x8..13x10).
"""
from types import SimpleNamespace
from unittest import mock

import pytest

import tt_bio.protenix as px
import tt_bio.tenstorrent as tt


@pytest.mark.parametrize("grid,expected_x", [
    ((8, 8), 8),
    ((8, 9), 8),
    ((10, 10), 8),
    ((11, 10), 8),
    ((13, 10), 8),
    ((6, 8), 6),
])
def test_dit_shoist_mm_caps_gx_at_8(monkeypatch, grid, expected_x):
    seen_grids = []

    class _FakeCoreCoord:
        def __init__(self, x, y):
            self.x, self.y = x, y

    class _FakeMMCfg:
        def __init__(self, **kw):
            g = kw["compute_with_storage_grid_size"]
            seen_grids.append((g.x, g.y))

    fake_ttnn = SimpleNamespace(
        bfloat16="bf16",
        CoreCoord=_FakeCoreCoord,
        MinimalMatmulConfig=_FakeMMCfg,
        UnaryOpType=SimpleNamespace(SIGMOID="sig"),
        UnaryWithParam=lambda op: op,
        layer_norm=lambda x, **kw: x,
        deallocate=lambda x: None,
        experimental=SimpleNamespace(minimal_matmul=lambda x, w, **kw: x),
    )

    monkeypatch.setattr(px, "ttnn", fake_ttnn)
    monkeypatch.setattr(tt, "COMPUTE_GRID_MAIN", grid)
    monkeypatch.setattr(tt, "lever", lambda name: name in ("dit_shoist", "dit_shoist_mm"))
    monkeypatch.setattr(tt, "mm_sigmoid", lambda ckc: "sigmoid")
    monkeypatch.setattr(tt, "is_wormhole", lambda: False)

    stub = SimpleNamespace(
        _dit_ckc=object(),
        _dit_shoist_weights=lambda dt: (None, None, None, None, None),
    )
    s_t = SimpleNamespace(dtype="fp32")
    px.DiffusionModule._dit_shoist(stub, s_t)

    assert seen_grids == [(expected_x, grid[1])]
