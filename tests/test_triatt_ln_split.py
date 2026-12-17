"""`triatt_ln.unit_split`: the TR / HM row split covers every row once in whole pieces of its cut (2 rows = 64 B of a
half tile at the finest), taking the 2-row cut on Blackhole where every core gets a whole unit and either the bias
lives in L1 (any non-divisible unit count) or DRAM bias skew is >= 1.2x the mean."""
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


@pytest.mark.parametrize("S,busiest_dram,busiest_l1", [
    (192, 16, 16), (224, 16, 16), (256, 18, 18), (320, 28, 28),
    (384, 40, 40), (448, 54, 54), (512, 80, 70), (640, 112, 108), (1024, 288, 274),
])
def test_fine_cut_only_on_a_skewed_split(monkeypatch, S, busiest_dram, busiest_l1):
    monkeypatch.setattr(TL, "SPLIT", 0)
    m = S * (S // 32)
    assert max(n for _, n in TL.unit_split(m, 120, fine=True, l1_bias=False)) == busiest_dram
    assert max(n for _, n in TL.unit_split(m, 120, fine=True, l1_bias=True)) == busiest_l1
    assert max(n for _, n in TL.unit_split(m, 120, fine=False, l1_bias=False)) % 16 == 0
    assert max(n for _, n in TL.unit_split(m, 120, fine=False, l1_bias=True)) % 16 == 0


@pytest.mark.parametrize("split", [1, 3, 6, 32])
def test_split_rejects_a_cut_off_the_64_byte_grid(monkeypatch, split):
    monkeypatch.setattr(TL, "SPLIT", split)
    with pytest.raises(AssertionError):
        TL.unit_split(512 * 16, 120)


def test_cb_bytes_cmp_batch_fits_blackhole():
    assert TL._cb_bytes(4, 17, 0, False, mb=4) < 600_000
    assert TL._cb_bytes(4, 17, 0, False, mb=4) > TL._cb_bytes(4, 17, 0, False, mb=1)
