"""transition_shard: the row height fills the grid exactly, and shapes it was not measured on keep their path."""
import pytest

pytest.importorskip("ttnn", reason="tenstorrent.py imports ttnn at module scope")

from tt_bio import tenstorrent as tt  # noqa: E402


@pytest.fixture(autouse=True)
def wormhole_grid(monkeypatch):
    monkeypatch.setattr(tt, "COMPUTE_GRID_MAIN", (8, 9))


@pytest.mark.parametrize("W,rows,grid", [
    (736, 9, (8, 9)),    # c730, the measured shape: 23 row tiles a core
    (256, 18, (8, 9)),
    (512, 9, (8, 9)),
    (1024, 5, (8, 8)),   # 32 tiles a row: no multiple of 9 fits, 8 rows of the grid do
    (1536, 3, (8, 9)),
])
def test_pair_rows_fill_the_grid(W, rows, grid):
    assert tt._transition_shard_rows(W, 256, 1024) == rows
    mt = rows * (-(-W // 32))
    assert tt._transition_shard_grid(mt, 32, 8) == grid
    assert mt // grid[1] <= tt._TRANSITION_SHARD_PM


def test_msa_transition_keeps_its_path():
    # 128 channels out are 4 tiles: no 8-column split, and 4x8 measured slower than interleaved.
    assert tt._transition_shard_rows(736, 128, 512) == 0
    assert tt._transition_shard_grid(368, 16, 4) is None


def test_a_block_that_does_not_fill_half_the_grid_declines():
    assert tt._transition_shard_grid(23 * 4, 32, 8) is None   # a 4-row remainder at W=736
    assert tt._transition_shard_grid(23 * 7, 32, 8) == (8, 7)


def test_blackhole_grid_takes_eight_columns(monkeypatch):
    monkeypatch.setattr(tt, "COMPUTE_GRID_MAIN", (11, 10))
    assert tt._transition_shard_rows(736, 256, 1024) == 10
    assert tt._transition_shard_grid(230, 32, 8) == (8, 10)


def test_lever_is_fast_only_and_rides_on_transition_bw():
    # The shard path runs only beside transition_bw, whose fixed K blocks keep the answer off the core
    # grid (release gate rg:l1-budget). Both are fast-only: normal failed its grade on pose-flip tails.
    assert "transition_shard" in tt.LEVERS
    assert "transition_shard" not in tt.UNGRADED_LEVERS
    assert {"transition_shard", "transition_bw"} <= tt.FAST_LEVERS
    assert not {"transition_shard", "transition_bw"} & tt.NORMAL_LEVERS
    assert "transition_shard" in tt.LATCH_STATS


def test_fc12_interleave_gives_each_core_column_its_fc1_then_fc2_block():
    import torch
    w1, w2 = torch.arange(4 * 16.).reshape(4, 16), -torch.arange(4 * 16.).reshape(4, 16)
    w12 = tt._fc12_interleave(w1, w2, gx=8)
    assert w12.shape == (4, 32)
    for j in range(8):
        assert torch.equal(w12[:, 4 * j:4 * j + 2], w1[:, 2 * j:2 * j + 2])
        assert torch.equal(w12[:, 4 * j + 2:4 * j + 4], w2[:, 2 * j:2 * j + 2])


def test_fc12_interleave_takes_three_weights_for_the_dit_pass():
    import torch
    ws = [k * torch.arange(4 * 48.).reshape(4, 48) for k in (1, -1, 2)]
    w = tt._fc12_interleave(*ws, gx=8)
    assert w.shape == (4, 144)
    for j in range(8):
        for i, wi in enumerate(ws):
            assert torch.equal(w[:, 18 * j + 6 * i:18 * j + 6 * i + 6], wi[:, 6 * j:6 * j + 6])


def test_fc12g_is_fast_only():
    assert "swiglu_fc12g" in tt.FAST_LEVERS and "silu_f32" in tt.FAST_LEVERS
    assert "swiglu_fc12g" not in tt.NORMAL_LEVERS | tt.UNGRADED_LEVERS


def test_dit_fc123g_kb_keeps_1sample_and_fits_5sample():
    # 1-sample (pm=2, pn=6, kt=24): keeps bw=8 in both bf16 and fp32 dest.
    assert tt._dit_fc123g_kb(2, 6, 24, 8, fp32_dest=False) == 8
    assert tt._dit_fc123g_kb(2, 6, 24, 8, fp32_dest=True) == 8
    # 5-sample BH fast (pm=8, pn=6, kt=24, bf16): steps bw down to 4 (812 KB <= 900 KB).
    assert tt._dit_fc123g_kb(8, 6, 24, 8, fp32_dest=False) == 4
    # 5-sample WH fast (pm=10, pn=6, kt=24, bf16): steps bw down to 3 (828 KB <= 900 KB).
    assert tt._dit_fc123g_kb(10, 6, 24, 8, fp32_dest=False) == 3
    # 5-sample BH normal (pm=8, pn=6, kt=24, fp32): steps bw down to 2 (892 KB <= 900 KB).
    assert tt._dit_fc123g_kb(8, 6, 24, 8, fp32_dest=True) == 2
    # 5-sample WH normal (pm=10, pn=6, kt=24, fp32): partials+out alone exceed 900 KB -> declines cleanly.
    assert tt._dit_fc123g_kb(10, 6, 24, 8, fp32_dest=True) is None
