"""`triatt_ln.unit_split`: the TR / HM row split covers every row once, in whole 2-row (64 B) pieces, and at 2 the
busiest core of a 120-core Blackhole grid holds 70 of Boltz-2's 512-token rows instead of 80."""
import pytest

pytest.importorskip("ttnn")
from tt_bio import triatt_ln as TL  # noqa: E402


@pytest.mark.parametrize("split", [16, 2])
@pytest.mark.parametrize("S", [256, 320, 384, 448, 512])
def test_split_covers_rows_once(monkeypatch, split, S):
    monkeypatch.setattr(TL, "SPLIT", split)
    m = S * (S // 32)
    parts = TL.unit_split(m, 120)
    assert sum(n for _, n in parts) == m
    t = 0
    for r0, n in parts:
        assert r0 == t and r0 % split == 0 and n % split == 0
        t += n


@pytest.mark.parametrize("split,busiest", [(16, 80), (2, 70)])
def test_busiest_core_at_512(monkeypatch, split, busiest):
    monkeypatch.setattr(TL, "SPLIT", split)
    assert max(n for _, n in TL.unit_split(512 * 16, 120)) == busiest
