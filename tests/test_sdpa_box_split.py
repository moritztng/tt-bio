"""sdpa_generic.box_split: the boxes tile every (sample, head, q chunk) unit exactly once, fit the grid, and the
busiest core holds the count returned. Opens no device."""
import pytest

pytest.importorskip("ttnn")

from tt_bio import sdpa_generic as SG                                       # noqa: E402


def _check(B, H, Q, cores):
    units, boxes = SG.box_split(B, H, Q, cores)
    seen = [(b, h, q) for b0, b1, h0, h1, q0, q1 in boxes
            for b in range(b0, b1) for h in range(h0, h1) for q in range(q0, q1)]
    assert sorted(seen) == [(b, h, q) for b in range(B) for h in range(H) for q in range(Q)]
    assert len(boxes) <= cores
    assert max((b1 - b0) * (h1 - h0) * (q1 - q0) for b0, b1, h0, h1, q0, q1 in boxes) == units
    return units


@pytest.mark.parametrize("B,H,Q,cores,units", [
    (5, 16, 8, 72, 10),    # Wormhole, 1024 aa DiT (2048 tokens / 256): whole heads would leave 16
    (5, 16, 4, 72, 5),     # Wormhole, 512 aa DiT: the factored split leaves 8
    (5, 16, 4, 110, 3),    # Blackhole: the run split, unchanged
    (1, 16, 2, 72, 1),
])
def test_boxes_cover_once_and_fit(B, H, Q, cores, units):
    assert _check(B, H, Q, cores) == units
