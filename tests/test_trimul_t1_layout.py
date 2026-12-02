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


def test_regroup_at_il4_takes_wider_groups(monkeypatch):
    """trimul_t1_il4g: OpenDDE v2's c_z 512 key at 4-row items fits 4 groups (8 + 8 + 8 + 8 launches); at the plan's
    own rows, or with the lever off, the plan's 8 groups and the lnpass layout stand."""
    from tt_bio import tenstorrent as T
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1461760)
    key = (16, 32, 16)
    assert TT.t1_regroup(key, False, 4) == 8 and TT.t1_regroup(key, False, 8) == 8
    with T.levers({"trimul_t1_il4g"}):
        assert TT.t1_regroup(key, False, 8) == 8
        g = TT.t1_regroup(key, False, 4)
        assert g == 4
        lay = TT.t1_layout(key, False, True, 4, True, None, g)
        assert [qn for _, qn, _, _ in lay] == [8, 8, 8, 8] and sum(ng for *_, ng in lay) == 16
