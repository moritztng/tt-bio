"""RFD4's default sample width: as many designs a device step as T1, the trimul's fused in-projection, can take in
one call within its byte budget, at most 16.

Run: python3 -m pytest tests/test_rfd4_width.py (no card)
"""
import inspect

import pytest

from tt_bio.rfd4.engine import T1_BUDGET_BYTES, T1_BYTES_PER_PAIR_ROW, DesignEngine, auto_width

GIB = 2 ** 30
from tt_bio.sample_chunks import resolve_sample_chunk_width


@pytest.mark.parametrize("n, width", [(64, 16), (128, 16), (192, 16), (224, 11), (255, 9), (256, 9), (288, 7),
                                      (320, 5), (352, 4), (384, 4), (448, 2), (512, 2), (544, 2), (545, 1),
                                      (1024, 1)])
def test_auto_width_is_the_widest_batch_t1_takes_whole_up_to_16(n, width):
    assert auto_width(n) == width
    padded = -(-n // 32) * 32
    assert width == 1 or T1_BYTES_PER_PAIR_ROW * padded ** 2 * width <= T1_BUDGET_BYTES
    assert width == 16 or T1_BYTES_PER_PAIR_ROW * padded ** 2 * (width + 1) > T1_BUDGET_BYTES


def test_auto_width_prices_t1_on_the_budget_t1_is_gated_on():
    tt = pytest.importorskip("tt_bio.tenstorrent")
    assert T1_BUDGET_BYTES == tt._TRIMUL_INPROJ_FUSED_BYTES


@pytest.mark.parametrize("n, dram, width", [(256, 32, 16), (352, 32, 16), (512, 32, 16), (1024, 32, 6),
                                             (256, 12, 16), (352, 12, 16), (512, 12, 9), (1024, 12, 2)])
def test_t1_share_width_is_priced_on_the_cap_t1_enforces(n, dram, width):
    # "t1_share": the same rule on a third of the part's DRAM (a p150a reports 32 GiB, a Wormhole chip 12 GiB),
    # so Wormhole still narrows where its DRAM binds, from 512 tokens
    assert auto_width(n, dram * GIB // 3) == width


def test_t1_share_never_prices_below_the_default_budget(monkeypatch):
    tt = pytest.importorskip("tt_bio.tenstorrent")
    monkeypatch.setattr(tt, "_dram_total_bytes", lambda device=None: 0)
    assert tt.t1_share_bytes() == T1_BUDGET_BYTES
    monkeypatch.setattr(tt, "_dram_total_bytes", lambda device=None: 12 * GIB)
    assert tt.t1_share_bytes() == 4 * GIB


def test_design_engine_defaults_to_auto():
    assert inspect.signature(DesignEngine).parameters["max_parallel_samples"].default == "auto"


def test_auto_width_is_rebalanced_over_the_designs_asked_for():
    # 20 designs at 128 tokens run as two lanes of 10, not 16 + 4; 8 at 256 run as one lane of 8
    assert resolve_sample_chunk_width(20, auto_width(128)) == 10
    assert resolve_sample_chunk_width(3, auto_width(128)) == 3
    assert resolve_sample_chunk_width(8, auto_width(256)) == 8
