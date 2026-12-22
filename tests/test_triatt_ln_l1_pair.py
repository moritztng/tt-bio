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


def test_l1_outs_gated_by_per_core_footprint(monkeypatch):
    # Boltz-2 H=4 S=512 "qgb" (~611 KB/core on 12x10) stays in L1; OpenDDE v2 H=16 S=512 (~2.45 MB/core)
    # must decline L1 so it never starves sdpa_tail or leaves bias in L1 for stock SDPA.
    alloc_mcs = []

    def fake_alloc(shape, dt, layout, dev, mc):
        alloc_mcs.append(mc)
        return SimpleNamespace(padded_shape=list(shape), shape=list(shape), dtype=dt, layout=layout,
                               memory_config=lambda: mc, buffer_address=lambda: 0, device=lambda: dev)

    monkeypatch.setattr(L.ttnn, "allocate_tensor_on_device", fake_alloc)
    monkeypatch.setattr(L, "_lcf", lambda dev: 1_461_760)
    monkeypatch.setattr(L, "_check", lambda *a, **k: None)
    monkeypatch.setattr(L, "_plan", lambda *a, **k: (1, 17, 2))
    monkeypatch.setattr(L, "b8_cols", lambda *a, **k: [(0, 16, 17)])
    from tt_bio import tenstorrent as TT
    monkeypatch.setattr(TT, "lever", lambda name: name in ("triatt_ln", "triatt_ln_b8", "triatt_ln_b8g"))
    monkeypatch.setattr(L, "_launch", lambda *a, **k: "ok")
    dev = SimpleNamespace(id=lambda: 0)
    mk = lambda shp: SimpleNamespace(**vars(_t(shp)), buffer_address=lambda: 0, device=lambda: dev)

    alloc_mcs.clear()
    assert L.ln_qkvgb_heads(mk([512, 512, 128]), mk([1, 128]), mk([1, 128]), mk([128, 32 * 17]),
                            ("hifi2",), 4, 32, 4, (12, 10), bias_heads=True, l1_outs="qgb") == "ok"
    assert alloc_mcs[0] == L.ttnn.L1_MEMORY_CONFIG and alloc_mcs[3] == L.ttnn.L1_MEMORY_CONFIG
    assert alloc_mcs[4] == L.ttnn.L1_MEMORY_CONFIG

    alloc_mcs.clear()
    assert L.ln_qkvgb_heads(mk([512, 512, 512]), mk([1, 512]), mk([1, 512]), mk([512, 32 * 65]),
                            ("hifi2",), 16, 32, 16, (12, 10), bias_heads=True, l1_outs="qgb") == "ok"
    assert all(mc == L.ttnn.DRAM_MEMORY_CONFIG for mc in alloc_mcs)


def test_tr2_downgrades_to_tr1_when_l1_outs_shrink_free_l1(monkeypatch):
    seen_plans = []

    def fake_alloc(shape, dt, layout, dev, mc):
        return SimpleNamespace(padded_shape=list(shape), shape=list(shape), dtype=dt, layout=layout,
                               memory_config=lambda: mc, buffer_address=lambda: 0, device=lambda: dev)

    def fake_launch(*args, **kwargs):
        seen_plans.append(args[11])
        return "ok"

    lcf_calls = iter([1_461_760, 393_856])
    monkeypatch.setattr(L.ttnn, "allocate_tensor_on_device", fake_alloc)
    monkeypatch.setattr(L, "_lcf", lambda dev: next(lcf_calls))
    monkeypatch.setattr(L, "_check", lambda *a, **k: None)
    monkeypatch.setattr(L, "_plan", lambda *a, **k: (1, 17, 2))
    monkeypatch.setattr(L, "b8_cols", lambda *a, **k: [(0, 16, 17)])
    monkeypatch.setattr(L, "L1_OUTS", "qkvb")
    monkeypatch.setattr(L, "MIN_FREE_L1", 400_000)
    monkeypatch.setattr(L, "TR_B8", True)
    from tt_bio import tenstorrent as TT
    monkeypatch.setattr(TT, "lever", lambda name: name in ("triatt_ln", "triatt_ln_b8", "triatt_ln_b8g", "pair_bfp8z", "triatt_ln_w8"))
    monkeypatch.setattr(L, "_launch", fake_launch)
    dev = SimpleNamespace(id=lambda: 0)
    mk = lambda shp, dt=L.ttnn.bfloat8_b: SimpleNamespace(
        padded_shape=shp, shape=shp, dtype=dt, layout=L.ttnn.TILE_LAYOUT,
        memory_config=lambda: L.ttnn.DRAM_MEMORY_CONFIG, buffer_address=lambda: 0, device=lambda: dev)

    assert L.ln_qkvgb_heads(mk([512, 512, 128]), mk([1, 128], L.ttnn.bfloat16), mk([1, 128], L.ttnn.bfloat16),
                            mk([128, 32 * 17]), ("hifi2",), 4, 32, 4, (11, 10),
                            transposed=True, bias_heads=True) == "ok"
    assert seen_plans == [(1, 17, 1)]


def test_plain_bias_excluded_from_l1_outs(monkeypatch):
    alloc_mcs = []

    def fake_alloc(shape, dt, layout, dev, mc):
        alloc_mcs.append((list(shape), mc))
        return SimpleNamespace(padded_shape=list(shape), shape=list(shape), dtype=dt, layout=layout,
                               memory_config=lambda: mc, buffer_address=lambda: 0, device=lambda: dev)

    monkeypatch.setattr(L.ttnn, "allocate_tensor_on_device", fake_alloc)
    monkeypatch.setattr(L, "_lcf", lambda dev: 1_461_760)
    monkeypatch.setattr(L, "_check", lambda *a, **k: None)
    monkeypatch.setattr(L, "_plan", lambda *a, **k: (1, 17, 2))
    monkeypatch.setattr(L, "b8_cols", lambda *a, **k: [(0, 16, 17)])
    monkeypatch.setattr(L, "L1_OUTS", "qkvb")
    monkeypatch.setattr(L, "MIN_FREE_L1", 400_000)
    monkeypatch.setattr(L, "TR_B8", True)
    from tt_bio import tenstorrent as TT
    monkeypatch.setattr(TT, "lever", lambda name: name in ("triatt_ln", "triatt_ln_b8", "triatt_ln_b8g", "pair_bfp8z", "triatt_ln_w8"))
    monkeypatch.setattr(L, "_launch", lambda *a, **k: "ok")
    dev = SimpleNamespace(id=lambda: 0)
    mk = lambda shp, dt=L.ttnn.bfloat8_b: SimpleNamespace(
        padded_shape=shp, shape=shp, dtype=dt, layout=L.ttnn.TILE_LAYOUT,
        memory_config=lambda: L.ttnn.DRAM_MEMORY_CONFIG, buffer_address=lambda: 0, device=lambda: dev)

    # bias_heads=False -> hm=0 -> bias stays in DRAM (plain [512, 512, 4] pads to 32 ch, 8x larger),
    # while q, k, v stay in L1.
    assert L.ln_qkvgb_heads(mk([512, 512, 128]), mk([1, 128], L.ttnn.bfloat16), mk([1, 128], L.ttnn.bfloat16),
                            mk([128, 32 * 17]), ("hifi2",), 4, 32, 4, (11, 10),
                            transposed=True, bias_heads=False) == "ok"
    assert alloc_mcs[0][1] == L.ttnn.L1_MEMORY_CONFIG
    assert alloc_mcs[1][1] == L.ttnn.L1_MEMORY_CONFIG
    assert alloc_mcs[2][1] == L.ttnn.L1_MEMORY_CONFIG
    assert alloc_mcs[4] == ([512, 512, 4], L.ttnn.DRAM_MEMORY_CONFIG)

    # bias_heads=True with hm downgraded to 0 after L1 allocation -> b_l1 must clear to DRAM too.
    alloc_mcs.clear()
    lcf_calls = iter([1_461_760, 365_000])
    monkeypatch.setattr(L, "_lcf", lambda dev: next(lcf_calls))
    assert L.ln_qkvgb_heads(mk([512, 512, 128]), mk([1, 128], L.ttnn.bfloat16), mk([1, 128], L.ttnn.bfloat16),
                            mk([128, 32 * 17]), ("hifi2",), 4, 32, 4, (11, 10),
                            transposed=True, bias_heads=True) == "ok"
    assert alloc_mcs[4] == ([512, 512, 4], L.ttnn.DRAM_MEMORY_CONFIG)


