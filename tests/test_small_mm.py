"""small_mm's Blackhole block table is well formed and the lever stays out of every graded set (card-free)."""
from tt_bio import tenstorrent as T


def test_small_mm_blocks_fit_their_shapes():
    for (site, kt, nt, _f32), rows in T._SMALL_MM_BH.items():
        floors = [f for f, _ in rows]
        assert floors == sorted(set(floors)), site  # below the first floor: the shipped program
        for _, (m, k, n, sh, sw) in rows:
            assert kt % k == 0 and n <= nt and m % sh == 0 and n % sw == 0, (site, kt, nt)
            assert sh * sw <= 4, (site, kt, nt)  # fp32 dest holds 4 tiles


def test_small_mm_is_ungraded():
    assert "small_mm" in T.LEVERS and "small_mm" in T.UNGRADED_LEVERS
    assert "small_mm" not in T.FAST_LEVERS | T.NORMAL_LEVERS
