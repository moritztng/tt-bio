"""`triatt_qkv._tail_ok` sizes the one-program tail against the live free L1, not a fixed fraction of the bank.

16 heads into a 512-wide projection needs 950 272 B of circular buffers: over 0.6 of a Blackhole bank (877 056 B),
under what an idle bank has free. The fixed fraction declined it on every call and the fold paid a gate multiply,
an unpitch copy and a separate out projection instead."""
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")
from tt_bio import triatt_qkv as Q  # noqa: E402

BH_BANK = 1461760


def _t(shape):
    return SimpleNamespace(padded_shape=shape, shape=shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG, device=lambda: None)


def test_cb_bytes_by_width():
    tb = 2048   # bf16 tile
    assert Q.tail_cb_bytes(16, 16) == (256 + 80 + 128) * tb == 950272
    assert Q.tail_cb_bytes(16, 16) > 0.6 * BH_BANK > Q.tail_cb_bytes(14, 14)   # c448 already fit the old gate
    assert Q.tail_cb_bytes(12, 12, biased=True) == (144 + 60 + 96 + 12) * tb


@pytest.mark.parametrize("free,ok", [(BH_BANK, True), (950272, True), (950271, False), (0, False)])
def test_gate_reads_free_l1(monkeypatch, free, ok):
    monkeypatch.setattr(Q, "_free_l1", lambda dev: free)
    S = 512
    o, g = _t([1, 16, S, 32]), _t([1, 16, S + 32, 32])   # g head-pitched, as triatt_ln writes it
    w = _t([512, 512])
    assert Q._tail_ok(o, g, w, None) is ok
