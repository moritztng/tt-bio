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
