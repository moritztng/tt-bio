"""Card-free: a pair transpose whose consumer is a layer_norm leaves that layer_norm room, at every width.

The multiplicative gate (`_transpose_memory_config`, 1.25x) prices the layer_norm's static circular buffers
as a fraction of the tensor, so at the top of its range it leaves 292 352 B per core on a Blackhole p300c.
That covers c <= 256 and not c 512, where the layer_norm needs 337 408 B (perf/opendde_v2/ln_cb_need.py, qb2
card 0). A OpenDDE v2 refiner at 352 pair tokens (c_z 512) was admitted with 306 688 B free and threw
"Statically allocated circular buffers ... clash with L1 buffers".
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn", reason="tenstorrent.py imports ttnn at module scope")

import ttnn  # noqa: E402

from tt_bio import tenstorrent as tt  # noqa: E402

BH_BANK, BH_GRID = 1461760, (11, 10)     # p300c: allocator bank bytes, 110 cores
WH_BANK, WH_GRID = 1466080, (8, 9)
LN_NEED = {128: 214528, 512: 337408}     # measured on BH, worst of three LN configs
WIDTHS = range(32, 2049, 32)


def _part(monkeypatch, bank, grid, small):
    monkeypatch.setattr(tt, "_device", None)
    monkeypatch.setattr(ttnn, "get_max_worker_l1_unreserved_size", lambda: bank)
    monkeypatch.setattr(tt, "COMPUTE_GRID_MAIN", grid)
    monkeypatch.setattr(tt, "_IS_SMALL_GRID", small)
    monkeypatch.setattr(tt, "_PAIR_BIAS_LN_CONSUMER_RESERVE", tt.PAIR_BIAS_LN_CONSUMER_RESERVE)


@pytest.fixture
def bh(monkeypatch):
    _part(monkeypatch, BH_BANK, BH_GRID, False)


@pytest.fixture
def wh(monkeypatch):
    _part(monkeypatch, WH_BANK, WH_GRID, True)


def pair(s, c):
    return SimpleNamespace(shape=(s, s, c), dtype=ttnn.bfloat16)


def l1(mc):
    return mc.buffer_type == ttnn.BufferType.L1


def free_per_core(t):
    return BH_BANK - tt._l1_bank_share(t.shape, 2)


def test_the_352_token_refiner_was_admitted_and_now_is_not(bh):
    t = pair(352, 512)
    assert l1(tt._transpose_memory_config(t))
    assert free_per_core(t) < LN_NEED[512]                  # 306 688 B: the throw
    assert not l1(tt._ln_transpose_memory_config(t))


def test_reserve_covers_the_measured_need():
    for c, need in LN_NEED.items():
        assert tt._ln_cb_reserve(c) >= need


@pytest.mark.parametrize("c", [64, 128, 256])
def test_blackhole_widths_shipped_today_do_not_move(bh, c):
    for s in WIDTHS:
        t = pair(s, c)
        assert l1(tt._ln_transpose_memory_config(t)) == l1(tt._transpose_memory_config(t)), s


@pytest.mark.parametrize("c", [384, 512])
def test_every_admitted_wide_tensor_leaves_the_layer_norm_room(bh, c):
    for s in WIDTHS:
        t = pair(s, c)
        if l1(tt._ln_transpose_memory_config(t)):
            assert free_per_core(t) >= LN_NEED[512], s


def test_wormhole_keeps_its_measured_reserve(wh):
    """At c 128 the WH floor (384 KiB) is the binding term, exactly the old pair-bias gate."""
    for s in WIDTHS:
        t = pair(s, 128)
        old = tt._l1_memory_config_if_it_fits(t, 1.0, reserve_per_core=tt.PAIR_BIAS_LN_CONSUMER_RESERVE)
        assert l1(tt._ln_transpose_memory_config(t)) == l1(old), s
