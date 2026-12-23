"""Gating and eligibility unit tests for Blackhole p30 RFD3 default-on levers.

Covers:
  - RFD3_MASKW_FAST (mwf) in tt_bio.rfd3_bias
  - RFD3_GCA_FUSED (gcaf) in tt_bio.rfd3.model + tt_bio.gca_attn
  - RFD3_DIT_MMG_PAD (mmgp) in tt_bio.rfd3.model + tt_bio.rfd4.swiglu_fused
  - RFD3_ATOM_PB_SCALE (apbs) in tt_bio.rfd3.model
"""

from __future__ import annotations

from types import SimpleNamespace


def test_rfd3_bh_p30_default_gating(monkeypatch):
    import tt_bio.rfd3.model as M
    import tt_bio.rfd3_bias as B
    import tt_bio.tenstorrent as TT

    for attr, fn in [
        ("_GCA_FUSED", M._gca_fused_on),
        ("_DIT_MMG_PAD", M._dit_mmg_pad_on),
        ("_ATOM_PB_SCALE", M._atom_pb_scale_on),
    ]:
        monkeypatch.setattr(M, attr, None)
        monkeypatch.setattr(M, "is_wormhole", lambda: False)
        assert fn() is True, f"{attr} should default ON on Blackhole"
        monkeypatch.setattr(M, "is_wormhole", lambda: True)
        assert fn() is False, f"{attr} should default OFF on Wormhole"

        monkeypatch.setattr(M, attr, False)
        monkeypatch.setattr(M, "is_wormhole", lambda: False)
        assert fn() is False, f"{attr}=0 should override BH default"

        monkeypatch.setattr(M, attr, True)
        monkeypatch.setattr(M, "is_wormhole", lambda: True)
        assert fn() is True, f"{attr}=1 should override WH default"

    monkeypatch.setattr(B, "_MASKW_FAST", None)
    monkeypatch.setattr(TT, "is_wormhole", lambda: False)
    assert B._maskw_fast_on() is True
    monkeypatch.setattr(TT, "is_wormhole", lambda: True)
    assert B._maskw_fast_on() is False

    monkeypatch.setattr(B, "_MASKW_FAST", False)
    monkeypatch.setattr(TT, "is_wormhole", lambda: False)
    assert B._maskw_fast_on() is False

    monkeypatch.setattr(B, "_MASKW_FAST", True)
    monkeypatch.setattr(TT, "is_wormhole", lambda: True)
    assert B._maskw_fast_on() is True


def test_gca_attn_eligible_guards(monkeypatch):
    import tt_bio.gca_attn as GA

    def mk(shape, pshape=None, dtype="bf16", layout="tile"):
        return SimpleNamespace(
            shape=shape,
            padded_shape=pshape or shape,
            dtype=dtype,
            layout=layout,
        )

    monkeypatch.setattr(GA.ttnn, "bfloat16", "bf16")
    monkeypatch.setattr(GA.ttnn, "TILE_LAYOUT", "tile")

    q = mk((40, 1, 1, 128), (40, 1, 32, 128))
    kv = mk((40, 1, 3, 256), (40, 1, 32, 256))
    m = mk((40, 1, 1, 3), (40, 1, 32, 32))
    assert GA.eligible(q, kv, m, n_head=4, head_dim=32) is True
    assert GA.eligible(q, kv, m, n_head=5, head_dim=32) is False
    assert GA.eligible(q, kv, m, n_head=4, head_dim=64) is False
    assert GA.eligible(mk((40, 1, 1, 128), (40, 1, 64, 128)), kv, m, n_head=4, head_dim=32) is False
    assert GA.eligible(q, kv, mk((41, 1, 1, 3), (41, 1, 32, 32)), n_head=4, head_dim=32) is False
    assert GA.eligible(q, kv, mk((40, 1, 1, 3), (40, 1, 32, 32), dtype="fp32"), n_head=4, head_dim=32) is False


def test_gca_attn_common_runtime_args_only_set_on_miss(monkeypatch):
    import tt_bio.gca_attn as GA
    import tt_bio.mm_generic as MMG

    k0 = SimpleNamespace(common_runtime_args=[1, 2, 3])
    k2 = SimpleNamespace(common_runtime_args=[4])
    ent = {"kernels": [k0, SimpleNamespace(), k2], "cbs": []}
    calls = []

    def mk_buf(addr, shape):
        return SimpleNamespace(
            shape=shape,
            device=lambda: SimpleNamespace(id=lambda: 0),
            buffer_address=lambda: addr,
        )

    monkeypatch.setattr(GA.ttnn, "allocate_tensor_on_device", lambda *a, **kw: mk_buf(999, (4, 1, 1, 128)))
    monkeypatch.setattr(GA.ttnn, "Shape", lambda s: tuple(s))
    monkeypatch.setattr(GA.ttnn, "bfloat16", "bf16")
    monkeypatch.setattr(GA.ttnn, "TILE_LAYOUT", "tile")
    monkeypatch.setattr(GA.ttnn, "DRAM_MEMORY_CONFIG", "dram")
    monkeypatch.setattr(GA.ttnn, "MathFidelity", SimpleNamespace(HiFi4="hifi4"))
    monkeypatch.setattr(GA.ttnn, "TensorAccessorArgs", lambda t: SimpleNamespace(get_compile_time_args=lambda: [7]))
    monkeypatch.setattr(GA.ttnn, "ProgramDescriptor", lambda **kw: ("pd", kw))
    monkeypatch.setattr(GA.ttnn, "generic_op", lambda tensors, mpd: calls.append(mpd))
    monkeypatch.setattr(GA, "_CACHE", {(0, 4, 4, 3, 0.125, "hifi4", ((7,), (7,), (7,), (7,))): ent})
    monkeypatch.setattr(MMG, "bound_mpd", lambda e, d, addrs: "cached_mpd")

    q = mk_buf(10, (4, 1, 1, 128))
    kv = mk_buf(20, (4, 1, 3, 256))
    m = mk_buf(30, (4, 1, 1, 3))
    GA.attn(q, kv, m, 0.125, n_head=4)

    assert calls == ["cached_mpd"]
    assert k0.common_runtime_args == [1, 2, 3]
    assert k2.common_runtime_args == [4]


def test_fc_mm_gate_plan_allow_padded_m(monkeypatch):
    import tt_bio.mm_gate as MG
    import tt_bio.rfd4.swiglu_fused as SW
    import tt_bio.tenstorrent as TT

    monkeypatch.setattr(SW.ttnn, "TILE_LAYOUT", "tile")
    monkeypatch.setattr(SW.ttnn, "bfloat16", "bf16")
    monkeypatch.setattr(SW.ttnn, "bfloat8_b", "bf8")
    monkeypatch.setattr(TT, "lever", lambda name: False)
    seen = []

    def fake_layout_pair(rows, n2, grid):
        seen.append((rows, n2, grid))
        return None

    monkeypatch.setattr(MG, "layout_pair", fake_layout_pair)

    x = SimpleNamespace(
        shape=(1, 100, 128),
        padded_shape=(1, 128, 128),
        dtype="bf16",
        layout="tile",
        is_sharded=lambda: False,
        volume=lambda: 100 * 128,
        device=lambda: SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=10, y=10)),
    )
    w12 = SimpleNamespace(
        shape=(128, 512),
        padded_shape=(128, 512),
        dtype="bf16",
        layout="tile",
        is_sharded=lambda: False,
    )
    assert SW._fc_mm_gate_plan(x, w12, None, allow_padded_m=False) is None
    assert seen == []
    assert SW._fc_mm_gate_plan(x, w12, None, allow_padded_m=True) is None
    assert seen == [(128, 512, (10, 10))]
