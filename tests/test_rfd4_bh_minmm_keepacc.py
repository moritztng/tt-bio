"""The Blackhole `minimal_matmul` table has two halves, and only one of them moves numerics.

Re-blocking is the half that buys the time (`(24, 12)` goes 312 -> 82 us). Destination
accumulation in f16 is the other half, and grading the two together failed the binder grade on
`Rg` at 128. `TT_BIO_TOK_MIN_MM_BH_KEEPACC` keeps every shape on the accumulation precision the
current default already uses.

That variant is not the BH table with one field flipped. DEST holds 8 tiles under f16
accumulation and 4 under fp32, so the BH blocks are not even legal when the precision is kept
(Run 11 died on `TT_FATAL: subblock_h * subblock_w <= max_dest_volume`), and a legal re-block is
not automatically a faster one. These pin the measured answer from Run 9's micro: two shapes beat
the default under fp32 accumulation, every other shape keeps the Wormhole blocks.
"""
import pytest

pytest.importorskip("ttnn")

from tt_bio.rfd4 import trunk  # noqa: E402

BH = trunk._TOK_MIN_MM_BH
WH = trunk._TOK_MIN_MM_WH
KEEP = trunk._TOK_MIN_MM_BH_KEEPACC
TBL = trunk._TOK_MIN_MM_BH_KEEPACC_TBL


def test_keepacc_overrides_only_the_two_shapes_that_measured_faster_in_fp32():
    assert KEEP.keys() == {(24, 12), (24, 96)}


def test_keepacc_never_accumulates_in_f16():
    """The whole point of the variant: no shape changes accumulation precision."""
    for key, spec in KEEP.items():
        assert spec[5] is False, key


def test_keepacc_falls_back_to_the_wormhole_blocks_everywhere_else():
    for key, spec in WH.items():
        assert TBL[key] == KEEP.get(key, spec), key
    assert TBL.keys() == WH.keys() | KEEP.keys()


def test_the_shape_wormhole_never_routed_is_the_one_that_carries_the_win():
    """`(24, 12)` has no WH entry at all, so its alternative is `ops.linear` at 312 us."""
    assert (24, 12) not in WH
    assert (24, 12) in BH and (24, 12) in KEEP


def test_the_blackhole_default_is_the_graded_half_not_the_failed_one():
    """The Blackhole table is opt-in (D-rfn-263); when enabled it defaults to keepacc.

    On the merged landing tree, keepacc lost to the Wormhole block table at 256 b32 l16 on both
    qb2 (-0.46%) and qb1 (-0.70% clock-scaled) and tied/lost at 128 b64. `TT_BIO_TOK_MIN_MM_BH=1`
    opts in for measurement, and `TT_BIO_TOK_MIN_MM_BH_KEEPACC` stays True so the graded-NO f16
    half is reachable only with `TT_BIO_TOK_MIN_MM_BH_KEEPACC=0`.
    """
    assert trunk._TOK_MIN_MM_USE_BH is False
    assert trunk._TOK_MIN_MM_BH_KEEPACC_ON is True


# --- DEST capacity: the half of the table that is not free to keep ------------------------------
# Run 11's first keepacc legs died on `TT_FATAL: subblock_h * subblock_w <= max_dest_volume`.
# DEST holds 8 tiles when the destination accumulates in f16 and 4 when it keeps fp32, and every
# BH entry was measured at area 8, so keeping fp32 accumulation makes the measured sub-block
# illegal. The clamp lives next to the accumulation decision, so it covers any future entry.


def test_bh_table_is_measured_at_the_f16_dest_capacity():
    for key, spec in BH.items():
        assert spec[3] * spec[4] <= 8, key


def test_wh_table_fits_dest_either_way():
    """WH never needed the clamp, which is why this only shows up on Blackhole."""
    for key, spec in WH.items():
        assert spec[3] * spec[4] <= 4, key


def test_the_measured_keepacc_blocks_fit_fp32_dest_without_a_clamp():
    """A measured entry is one that ran, so none of them needs the guard below."""
    for key, spec in KEEP.items():
        assert spec[3] * spec[4] <= 4, key


def test_flipping_the_bh_table_instead_of_measuring_it_would_have_been_illegal():
    """This is the Run 11 crash, kept as the reason the variant is a measured table."""
    flipped = {k: v[:5] + (False,) for k, v in BH.items()}
    illegal = {k for k, v in flipped.items() if v[3] * v[4] > 4}
    assert illegal == {k for k in BH if BH[k][3] * BH[k][4] > 4}
    assert (24, 12) in illegal


def test_dest_subblock_fits_the_cap_and_divides_the_block():
    for h in range(1, 17):
        for w in range(1, 17):
            for cap in (4, 8):
                sh, sw = trunk._dest_subblock(h, w, cap)
                assert sh * sw <= cap and h % sh == 0 and w % sw == 0, (h, w, cap)
                assert sh <= h and sw <= w


def test_dest_subblock_is_maximal():
    """A smaller sub-block than DEST allows costs math throughput for nothing."""
    for h, w, cap, want_area in ((8, 4, 8, 8), (8, 4, 4, 4), (2, 4, 4, 4), (3, 5, 8, 5), (1, 8, 8, 8)):
        sh, sw = trunk._dest_subblock(h, w, cap)
        assert sh * sw == want_area, (h, w, cap, sh, sw)


def test_every_dispatched_entry_ends_on_a_legal_sub_block():
    """Guard for a future table entry, applied the way `_tok_min_mm_linear` applies it.

    A sub-block is legal when it tiles the block and fits DEST. `(24, 72)` on the f16 table is
    why the repair cannot be `sh * sw > cap` alone: it is blocked `N_block=6, subblock_w=4`,
    which fits DEST at area 8 and still does not tile the block. RFD4 never dispatches that
    shape (it packs qkvg, `(24, 96)`), so it only ever cost a test.
    """
    for tbl in (BH, TBL):
        for key, spec in tbl.items():
            mb, _, nb, sh, sw, f16 = spec
            for mb_eff in (mb, 4, 2):  # `mt < mb` takes the short-M fallback
                if mb_eff > mb:
                    continue
                cap = 8 if f16 else 4
                h, w = sh, sw
                if h * w > cap or mb_eff % h or nb % w:
                    h, w = trunk._dest_subblock(mb_eff, nb, cap)
                assert h * w <= cap and mb_eff % h == 0 and nb % w == 0, (key, mb_eff)
