"""trimul_tail.t1_layout: the launches cover every [a | b] and g_out tile once, in order; off means t1_group's split."""
import pytest

from tt_bio import trimul_tail as TT

KEYS = [(16, 32, 16), (12, 24, 12), (14, 28, 14), (12, 16, 12), (8, 16, 8), (4, 8, 4)]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("lnpass", [False, True])
def test_layout_covers_every_tile(key, w8, lnpass):
    kt, ct2, ntg = key
    lay = TT.t1_layout(key, w8, lnpass)
    q = n = 0
    for q0, qn, n0, ng in lay:
        assert (q0, n0) == (q, n) and qn > 0
        q, n = q + qn, n + ng
    assert (q, n) == (ct2, ntg)
    if not lnpass:
        groups = TT.t1_plan(key, w8)[0]
        assert lay == [TT.t1_group(ct2, ntg, groups, g) for g in range(groups)]


def test_c512_takes_five_launches():
    assert [qn for _, qn, _, _ in TT.t1_layout((16, 32, 16), False, True)] == [4, 8, 8, 8, 4]
    assert len(TT.t1_layout((16, 32, 16), False, False)) == 8
