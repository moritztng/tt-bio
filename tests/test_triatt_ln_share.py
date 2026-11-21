"""`triatt_ln` LN_SHARE applies only with two plain-read column groups writing bfp8 q|k|v. Bit-exactness of the pair
handshake, odd rows per pair included (608), is a device check: perf/spd_m_protenix/tl_attr.py exact_vs_first."""
import pytest

pytest.importorskip("ttnn")
from tt_bio import triatt_ln as TL  # noqa: E402


def test_gate(monkeypatch):
    monkeypatch.setattr(TL, "LN_SHARE", True)
    assert TL._share(2, False, 12, True)
    assert not TL._share(2, False, 12, False)   # bf16 outputs are write-bound: slower shared
    assert not TL._share(1, False, 12, True)
    assert not TL._share(2, True, 12, True)
    assert not TL._share(2, False, 0, True)
    monkeypatch.setattr(TL, "LN_SHARE", False)
    assert not TL._share(2, False, 12, True)


@pytest.mark.parametrize("gx,gy", [(11, 10), (13, 10), (8, 8)])
def test_raster_rects_cover_each_group(gx, gy):
    """triatt_ln_wmc multicasts each column group's weights to its raster range: at most three rectangles that cover
    exactly that range, the sender (the range's first core) first."""
    for g in range(1, 8):
        per = gx * gy // g
        for k in range(g):
            a = k * per
            rects = TL.raster_rects(a, a + per, gx)
            assert len(rects) <= 3 and rects[0][:2] == (a % gx, a // gx)
            cells = sorted(y * gx + x for x0, y0, x1, y1 in rects for y in range(y0, y1 + 1) for x in range(x0, x1 + 1))
            assert cells == list(range(a, a + per))
