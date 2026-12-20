"""Card-free checks on `tok_mm_wide`'s exact-shape minimal_matmul table (state/rfn/WH-TOKMM.md)."""
import pytest

TR = pytest.importorskip("tt_bio.rfd4.trunk")


def test_exact_blocks_keep_the_k_order():
    # Bit-identical to the (kt, nt) entry only while every output tile sums K in the same blocks.
    for (mt, kt, nt), (mb, kb, nb, sh, sw, _) in TR._TOK_MIN_MM_WH_EXACT.items():
        assert kb == TR._TOK_MIN_MM_WH[(kt, nt)][1]
        assert mt % mb == 0 and nt % nb == 0, "a partial edge block pays padding the sweep never measured"
        assert mb % sh == 0 and nb % sw == 0


def test_lever_is_named():
    from tt_bio import tenstorrent as T
    assert "tok_mm_wide" in T.UNGRADED_LEVERS
    assert T.parse_levers("+tok_mm_wide", frozenset()) == {"tok_mm_wide"}
