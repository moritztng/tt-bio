"""`triatt_ln.unit_split`: the TR / HM row split covers every row once in whole pieces of its cut (2 rows = 64 B of a
half tile at the finest), and the fine cut is taken only where every core gets a whole unit and whole units leave the
busiest core >= 1.2x the mean."""
import pytest

pytest.importorskip("ttnn")
from tt_bio import triatt_ln as TL  # noqa: E402


@pytest.mark.parametrize("split", [16, 8, 4, 2])
@pytest.mark.parametrize("S", [64, 128, 256, 320, 384, 448, 512, 640, 1024])
def test_split_covers_rows_once(monkeypatch, split, S):
    monkeypatch.setattr(TL, "SPLIT", split)
    m = S * (S // 32)
    parts = TL.unit_split(m, 120)
    assert len(parts) == 120 and sum(n for _, n in parts) == m
    t = 0
    for r0, n in parts:
        assert r0 == t and r0 % split == 0 and n % split == 0
        t += n


@pytest.mark.parametrize("S,busiest", [(192, 16), (224, 16), (256, 18), (320, 28), (384, 40), (448, 54), (512, 80),
                                       (640, 112), (1024, 288)])
def test_fine_cut_only_on_a_skewed_split(monkeypatch, S, busiest):
    monkeypatch.setattr(TL, "SPLIT", 0)
    m = S * (S // 32)
    assert max(n for _, n in TL.unit_split(m, 120, fine=True)) == busiest
    assert max(n for _, n in TL.unit_split(m, 120, fine=False)) % 16 == 0


@pytest.mark.parametrize("split", [1, 3, 6, 32])
def test_split_rejects_a_cut_off_the_64_byte_grid(monkeypatch, split):
    monkeypatch.setattr(TL, "SPLIT", split)
    with pytest.raises(AssertionError):
        TL.unit_split(512 * 16, 120)
