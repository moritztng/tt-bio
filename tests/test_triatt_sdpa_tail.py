# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Card-free unit tests for triatt_sdpa_tail planning and lever gating."""

import pytest

pytest.importorskip("ttnn")
from tt_bio import opendde, tenstorrent as TT, triatt_sdpa_tail as ST  # noqa: E402


def test_core_groups_disjoint_96():
    for grid in ((10, 10), (11, 10), (12, 8), (13, 10)):
        groups = ST.core_groups(grid)
        assert len(groups) == 6
        seen = set()
        for coords in groups:
            assert len(coords) == 16
            xs = [x for x, _ in coords]
            ys = [y for _, y in coords]
            span = (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)
            assert span in ((2, 8), (8, 2))
            for x, y in coords:
                assert 0 <= x < grid[0] and 0 <= y < grid[1]
                assert (x, y) not in seen
                seen.add((x, y))
        assert len(seen) == 96
    for grid in ((8, 8), (8, 9), (9, 10)):
        groups = ST.core_groups(grid)
        assert len(groups) == 4
        seen = set()
        for coords in groups:
            assert len(coords) == 16
            xs = [x for x, _ in coords]
            ys = [y for _, y in coords]
            assert (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1) == (2, 8)
            for x, y in coords:
                assert 0 <= x < grid[0] and 0 <= y < grid[1]
                assert (x, y) not in seen
                seen.add((x, y))
        assert len(seen) == 64
    assert ST.core_groups((7, 8)) == []
    assert ST.core_groups((8, 7)) == []


def test_plan_chunks_and_batch_split():
    assert ST.plan_chunks(256, 256) == (256, 256, 6, 1)
    assert ST.plan_chunks(512, 512) == (256, 512, 3, 2)
    assert ST.plan_chunks(1024, 1024) == (192, 1024, 1, 6)
    assert ST.plan_chunks(128, 128) == (128, 128, 6, 1)
    assert ST.plan_chunks(32, 32) is None
    assert ST.plan_chunks(96, 96) is None
    assert ST.plan_chunks(64, 40) is None
    assert ST.plan_chunks(1056, 1056) is None
    assert ST.plan_chunks(250, 250) is None

    for B, pf in ((64, 6), (256, 6), (512, 3), (1024, 1)):
        for align in ((8, 16) if B >= pf * 16 else (8,)):
            ranges = ST._split_mult(B, pf, align)
            assert len(ranges) == pf
            assert ranges[0][0] == 0 and ranges[-1][1] == B
            for i, (a, b) in enumerate(ranges):
                assert a < b and (b - a) % align == 0 and a % align == 0
                if i > 0:
                    assert ranges[i - 1][1] == a


def test_lever_registered_and_on_only_in_bh_s16():
    from tt_bio import boltz2

    assert "triatt_sdpa_tail" in TT.LEVERS
    # Boltz-2 Blackhole normal carries it since the 2026-12-16 re-grade (TM +0.0003 [-0.0083, +0.0075] on the
    # 512-token crops of the 11-complex set, the only size at which it acts).
    assert "triatt_sdpa_tail" in boltz2.BH_LEVERS_NORMAL
    assert "triatt_sdpa_tail" in boltz2.WH_LEVERS_NORMAL
    assert "triatt_sdpa_tail" in TT.UNGRADED_LEVERS
    assert "triatt_sdpa_tail" not in TT.NORMAL_LEVERS
    assert "triatt_sdpa_tail" not in TT.FAST_LEVERS
    assert "triatt_sdpa_tail" in opendde.BH_S16 <= opendde.BH_NORMAL_LEVERS
    assert "triatt_sdpa_tail" in opendde.WH_PVD_N <= opendde.NORMAL_LEVERS
    assert "triatt_sdpa_tail" in opendde.WH_PVD_F <= opendde.WH_FAST_LEVERS


def test_zt_r_choices_cut_the_largest_row_range():
    """Boltz-2 at 512 on a 12x10 Galaxy chip: 15 row ranges, 4-row z^T blocks bring the largest range from 48 rows to
    36 (bit-exact, -0.36 ms a call); OpenDDE's 3 ranges gain < 1/16 from it and keep 16-row blocks."""
    from tt_bio.triatt_sdpa_tail import zt_r_choices
    assert zt_r_choices(512, 15, True) == (4, 8, 16)
    assert zt_r_choices(512, 3, True)[0] == 16
    assert zt_r_choices(512, 16, True)[0] == 16
    assert zt_r_choices(512, 15, False) == (8,)


def test_v4_and_dataflow_defaults():
    from tt_bio import boltz2

    assert ST.TAIL_STREAMING == 4
    assert ST.SUBEXP_MATH_TILES == 6
    assert ST.QK_SEED_SRCB == 4
    assert ST.ZT_NCRISC_TILES == 3
    assert ST.ZIN_PREFETCH is True
    assert ST.READ_PACE == 8
    assert ST.ZT_VAR_BLK is True
    assert ST.ZIN_EARLY is True
    assert ST.KV_TRID is True
    assert ST.EXP_CONT is True
    assert ST.FAST_RECIP == 0  # graded off: see state/bzg/KLSDPA2.md
    assert "triatt_lofi_sn" in boltz2.BH_LEVERS_NORMAL
    assert "triatt_lofi" not in boltz2.BH_LEVERS_NORMAL
    assert "triatt_lofi" in boltz2.BH_LEVERS_FAST
    assert "triatt_lofi_sn" not in boltz2.WH_LEVERS_NORMAL
    assert "triatt_lofi" not in boltz2.WH_LEVERS_NORMAL



def test_core_groups_h4_odd_edge():
    expected = {(10, 10): 25, (11, 10): 27, (13, 10): 32, (8, 9): 18}
    for grid, n_exp in expected.items():
        groups = ST.core_groups(grid, H=4)
        assert len(groups) == n_exp
        seen = set()
        for coords in groups:
            assert len(coords) == 4
            for x, y in coords:
                assert 0 <= x < grid[0] and 0 <= y < grid[1]
                assert (x, y) not in seen
                seen.add((x, y))
        assert len(seen) == 4 * n_exp


def test_core_groups_mol1_h10_h14():
    for H, expected in ((10, {(11, 10): 10, (12, 10): 12, (10, 10): 10, (8, 9): 6}),
                        (14, {(11, 10): 6, (12, 10): 7, (10, 10): 6, (8, 9): 5})):
        ring = H // 2
        for grid, n_exp in expected.items():
            groups = ST.core_groups(grid, H)
            assert len(groups) == n_exp, (H, grid, len(groups))
            seen = set()
            for coords in groups:
                assert len(coords) == H
                xs = [x for x, _ in coords]
                ys = [y for _, y in coords]
                span = (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)
                assert span in ((2, ring), (ring, 2))
                for x, y in coords:
                    assert 0 <= x < grid[0] and 0 <= y < grid[1]
                    assert (x, y) not in seen
                    seen.add((x, y))
        assert ST.plan_chunks(512, 512, len(ST.core_groups((11, 10), H))) is not None
