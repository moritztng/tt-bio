"""The Blackhole `minimal_matmul` table has two halves, and only one of them moves numerics.

Re-blocking is the half that buys the time (`(24, 12)` goes 312 -> 82 us). Destination
accumulation in f16 is the other half, and exactly two shapes newly take it: `(24, 12)`, which
Wormhole never routed through `minimal_matmul`, and `(24, 24)`, where the Wormhole table measured
f32 accumulation as the faster choice. Grading the two halves together failed the binder grade on
`Rg` at 128, so `TT_BIO_TOK_MIN_MM_BH_KEEPACC` keeps every shape on the accumulation precision the
current default already uses. These pin that the variant is derived, not hand-copied: a new BH
entry inherits the rule instead of quietly shipping f16 accumulation.
"""
import pytest

pytest.importorskip("ttnn")

from tt_bio.rfd4 import trunk  # noqa: E402

BH = trunk._TOK_MIN_MM_BH
WH = trunk._TOK_MIN_MM_WH
KEEP = trunk._TOK_MIN_MM_BH_KEEPACC


def test_keepacc_covers_exactly_the_bh_shapes():
    assert KEEP.keys() == BH.keys()


def test_keepacc_keeps_every_blocking_choice_of_the_bh_table():
    """Only the accumulation field may differ, or the variant would measure something else."""
    for key in BH:
        assert KEEP[key][:5] == BH[key][:5], key


def test_keepacc_takes_its_accumulation_from_todays_default():
    """WH's choice where WH has one, fp32 for a shape WH never ran."""
    for key, spec in KEEP.items():
        expected = bool(WH[key][5]) if key in WH else False
        assert spec[5] is expected, key


def test_the_two_shapes_that_newly_move_accumulation_are_the_ones_we_think():
    moved = {k for k in BH if bool(BH[k][5]) is not bool(KEEP[k][5])}
    assert moved == {(24, 12), (24, 24)}


def test_both_env_gates_default_off():
    """Blackhole defaults must not carry either half until a grade says so."""
    assert trunk._TOK_MIN_MM_USE_BH is False
    assert trunk._TOK_MIN_MM_BH_KEEPACC_ON is False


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


def test_keepacc_entries_that_drop_f16_no_longer_fit_dest_unclamped():
    """Without a clamp these are exactly the configs that TT_FATAL."""
    offenders = {k for k, s in KEEP.items() if not s[5] and s[3] * s[4] > 4}
    assert offenders == {k for k in BH if BH[k][3] * BH[k][4] > 4}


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


def test_every_keepacc_entry_clamps_to_a_legal_sub_block():
    for key, spec in KEEP.items():
        mb, _, nb, sh, sw, f16 = spec
        cap = 8 if f16 else 4
        if sh * sw > cap:
            sh, sw = trunk._dest_subblock(min(sh, mb), min(sw, nb), cap)
        assert sh * sw <= cap and mb % sh == 0 and nb % sw == 0, key
