"""`triatt_ln` takes an L1-interleaved pair (the ending block's transpose) and declines on a CB clash.

The ending block's transposed pair sits in L1 where the norm's CBs still fit beside it. `_check` used to refuse any
non-DRAM x, so that block paid a separate layer_norm and qkv projection. `_plan` already prices the CBs against the
live free L1, so the refusal is gone; the program cache keys on x's buffer type because the reader's
TensorAccessorArgs compile it in, and a launch the allocator refuses declines instead of raising."""
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")
from tt_bio import triatt_ln as L  # noqa: E402


def _t(shape, mc=None):
    mc = mc or ttnn.DRAM_MEMORY_CONFIG
    return SimpleNamespace(padded_shape=shape, shape=shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           memory_config=lambda: mc)


@pytest.fixture(autouse=True)
def _no_guards(monkeypatch):
    monkeypatch.setattr(L.ops, "taping", lambda: False)
    monkeypatch.setattr(L.dest_guard, "exposed_args", lambda *a, **k: False)


@pytest.mark.parametrize("mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
def test_interleaved_pair_accepted(mc):
    K = 256
    assert L._check(_t([256, 256, K], mc), _t([K, 32 * 17]), _t([1, K]), _t([1, K]), (None, None, True, None)) is None


def test_sharded_pair_declined():
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
    K = 256
    assert L._check(_t([256, 256, K], mc), _t([K, 32 * 17]), _t([1, K]), _t([1, K]), (None, None, True, None)) \
        == "memcfg"


def test_cb_clash_declines_and_frees_outputs(monkeypatch):
    freed = []

    def clash(*a, **k):
        raise RuntimeError("Statically allocated circular buffers on core range ... clash with L1 buffers")

    monkeypatch.setattr(L.ttnn, "generic_op", clash)
    monkeypatch.setattr(L.ttnn, "deallocate", freed.append)
    monkeypatch.setattr(L, "_build", lambda *a, **k: {"kernels": [SimpleNamespace()] * 3, "sems": [], "cbs": []})
    monkeypatch.setattr(L.ttnn, "ProgramDescriptor", lambda **k: None)
    dev = SimpleNamespace(id=lambda: 0)
    buf = lambda shp, mc=None: SimpleNamespace(**vars(_t(shp, mc)), buffer_address=lambda: 0, device=lambda: dev)  # noqa: E731
    x = buf([256, 256, 256], ttnn.L1_MEMORY_CONFIG)
    outs = [buf([1, 8, 256, 32]) for _ in range(5)]
    before = L.STATS[1]
    assert L._launch(x, buf([256, 544]), buf([1, 256]), buf([1, 256]), outs, (13, 10), ("hifi2",), 1e-5, 8, 8, 16,
                     (1, 17, 2)) is None
    assert freed == outs and L.STATS[1] == before + 1
    assert any(k[0] == "cb_clash" for k in L.REJECTS)
