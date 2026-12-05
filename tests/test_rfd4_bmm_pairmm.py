"""CPU unit tests for RFD4 pair_mm, DW_2D, narrow pair-bias, and BMM layout plans.

Covers:
1. `pair_mm._BLOCK_TR` and `_BLOCK_TR_NARROW` (RFD4 TriMul/PairTransition/narrow pair-bias shapes).
2. `mm_layout._dw_2d_config` (BH `(12, 32)` 8x6 `tr_m=False`, `bw=64` with 4x-in0 `transpose_a` CB budget,
   `Kt >= 32` + `bfloat8_b` eligibility) and `_bmm_plan` (plan-less rank-4+ batched DRAM matmuls).
3. `autograd._mmvjp_dx_narrow_ok`, `_MMVJP_DX_KT_NT`, and `bmm_program_config` `in0_block_w=2` for
   `transpose_a=True` 8x8x8 TriMul dB.
"""

from __future__ import annotations

import types

import tt_bio.autograd as ag
import tt_bio.mm_layout as ml
import tt_bio.pair_mm as pm


class _FakeMemCfg:
    def __init__(self, buf_type, layout):
        self.buffer_type = buf_type
        self.memory_layout = layout


class _FakeTensor:
    def __init__(self, shape, dtype, layout, *, sharded=False, buf_type="DRAM", mem_layout="INTERLEAVED", dev=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.layout = layout
        self._sharded = sharded
        self._mc = _FakeMemCfg(buf_type, mem_layout)
        self._dev = dev

    def is_sharded(self):
        return self._sharded

    def memory_config(self):
        return self._mc

    def device(self):
        return self._dev


def _patch_ttnn(monkeypatch):
    fake_ttnn = types.SimpleNamespace(
        TILE_SIZE=32,
        TILE_LAYOUT="TILE",
        bfloat16="bf16",
        bfloat8_b="bf8",
        float32="fp32",
        BufferType=types.SimpleNamespace(DRAM="DRAM", L1="L1"),
        TensorMemoryLayout=types.SimpleNamespace(INTERLEAVED="INTERLEAVED"),
        MinimalMatmulConfig=lambda **kw: types.SimpleNamespace(**kw),
        MatmulMultiCoreReuseMultiCastProgramConfig=lambda **kw: types.SimpleNamespace(**kw),
        MatmulMultiCoreReuseProgramConfig=lambda **kw: types.SimpleNamespace(**kw),
    )
    monkeypatch.setattr(pm, "ttnn", fake_ttnn)
    monkeypatch.setattr(ml, "ttnn", fake_ttnn)
    monkeypatch.setattr(ag, "ttnn", fake_ttnn)
    return fake_ttnn


def test_pair_mm_rfd4_shapes_and_narrow_bias(monkeypatch):
    ft = _patch_ttnn(monkeypatch)
    import tt_bio.tenstorrent as tt_mod
    monkeypatch.setattr(tt_mod, "lever", lambda name: name in ("pair_mm", "pair_mm_tr"))
    monkeypatch.setattr(tt_mod, "COMPUTE_GRID_MAIN", (12, 10))
    monkeypatch.setattr(tt_mod, "_mm_core_coord", lambda x, y: (x, y))
    monkeypatch.setattr(pm, "_wormhole", lambda: False)

    # PairTransition & TriMul shapes on Blackhole 12x10 (including m=16 override on (12, 32))
    for (B, K, N_out), expected in [
        ((4, 384, 768), (8, 4, 4, 1, 4)),    # (12, 24)
        ((4, 768, 384), (8, 8, 2, 4, 1)),    # (24, 12)
        ((4, 384, 1024), (16, 6, 4, 1, 4)),  # (12, 32) BH m=16
        ((4, 1024, 384), (8, 8, 2, 2, 2)),   # (32, 12)
        ((4, 1408, 384), (8, 11, 2, 2, 2)),  # (44, 12) fused in_proj+g_out dX
        ((4, 256, 384), (8, 8, 2, 1, 2)),    # (8, 12)
        ((4, 384, 256), (8, 6, 4, 1, 4)),    # (12, 8)
        ((1, 384, 384), (8, 6, 2, 2, 2)),    # (12, 12) Kb=6 preserves step-1 grad cosine & beats Kb=4 in h2
    ]:
        x = _FakeTensor((B, 256, 256, K), ft.bfloat16, ft.TILE_LAYOUT)
        w = _FakeTensor((K, N_out), ft.bfloat16, ft.TILE_LAYOUT)
        cfg = pm.config(x, w)
        assert cfg is not None
        assert (cfg.M_block_size, cfg.K_block_size, cfg.N_block_size, cfg.subblock_h, cfg.subblock_w) == expected

    # BH bfloat8_b override for (44, 12) fused in_proj+g_out dX
    cfg_44_b8 = pm.config(_FakeTensor((4, 256, 256, 1408), ft.bfloat8_b, ft.TILE_LAYOUT),
                          _FakeTensor((1408, 384), ft.bfloat8_b, ft.TILE_LAYOUT))
    assert (cfg_44_b8.M_block_size, cfg_44_b8.K_block_size, cfg_44_b8.N_block_size) == (16, 11, 2)

    # On Wormhole 8x8, (12, 32) stays on L1-safe Mb=8
    monkeypatch.setattr(tt_mod, "COMPUTE_GRID_MAIN", (8, 8))
    cfg_wh = pm.config(_FakeTensor((4, 256, 256, 384), ft.bfloat16, ft.TILE_LAYOUT),
                       _FakeTensor((384, 1024), ft.bfloat16, ft.TILE_LAYOUT))
    assert (cfg_wh.M_block_size, cfg_wh.K_block_size, cfg_wh.N_block_size) == (8, 4, 4)
    monkeypatch.setattr(tt_mod, "COMPUTE_GRID_MAIN", (12, 10))

    # Sharded inputs are rejected by config()
    assert pm.config(_FakeTensor((4, 256, 256, 384), ft.bfloat16, ft.TILE_LAYOUT, sharded=True),
                     _FakeTensor((384, 1024), ft.bfloat16, ft.TILE_LAYOUT)) is None

    # Narrow tile-padded pair-bias projections: [4,256,256,384] @ [384,24] and [262144,24] @ [24,384]
    x_pb = _FakeTensor((4, 256, 256, 384), ft.bfloat16, ft.TILE_LAYOUT)
    w_pb = _FakeTensor((384, 24), ft.bfloat16, ft.TILE_LAYOUT)
    cfg_pb = pm.config(x_pb, w_pb)
    assert cfg_pb is not None
    assert (cfg_pb.M_block_size, cfg_pb.K_block_size, cfg_pb.N_block_size) == (8, 12, 1)

    x_dx = _FakeTensor((262144, 24), ft.bfloat16, ft.TILE_LAYOUT)
    w_dx = _FakeTensor((384, 24), ft.bfloat16, ft.TILE_LAYOUT)
    cfg_dx = pm.config(x_dx, w_dx, transpose_b=True)
    assert cfg_dx is not None
    assert (cfg_dx.M_block_size, cfg_dx.K_block_size, cfg_dx.N_block_size) == (4, 1, 4)

    # On Wormhole, narrow tile-padded stays declined (pair_linear serves it)
    monkeypatch.setattr(pm, "_wormhole", lambda: True)
    assert pm.config(x_pb, w_pb) is None


def test_pair_mm_or_linear_program_config(monkeypatch):
    ft = _patch_ttnn(monkeypatch)
    monkeypatch.setattr(pm, "armed", lambda: True)
    calls = []
    monkeypatch.setattr(pm, "matmul", lambda *a, **kw: calls.append("mm") or "MM_OUT")
    fallback = lambda *a, **kw: calls.append("lin") or "LIN_OUT"
    x = _FakeTensor((4, 256, 256, 256), ft.bfloat16, ft.TILE_LAYOUT)
    w = _FakeTensor((256, 384), ft.bfloat16, ft.TILE_LAYOUT)

    # Unfused program_config (e.g. TriMul.out_proj) routes through pair_mm.matmul
    unfused_pc = types.SimpleNamespace(fused_activation=None)
    assert pm.or_linear(fallback, x, w, program_config=unfused_pc) == "MM_OUT"

    # Fused program_config (e.g. SiLU) stays on linear fallback
    fused_pc = types.SimpleNamespace(fused_activation="silu")
    assert pm.or_linear(fallback, x, w, program_config=fused_pc) == "LIN_OUT"
    assert calls == ["mm", "lin"]


def test_mm_layout_dw_2d_config_and_bmm_plan(monkeypatch):
    ft = _patch_ttnn(monkeypatch)
    ml._dw_2d_config.cache_clear()

    # TriMul in_proj dW (Mt=12, Nt=32, Kt=2048) on BH 12x10 -> 8x6 pm=2 pn=4 tr_m=False
    cfg_in = ml._dw_2d_config(12, 32, 2048, 12, 10)
    assert cfg_in.compute_with_storage_grid_size == (8, 6)
    assert (cfg_in.per_core_M, cfg_in.per_core_N, cfg_in.in0_block_w, cfg_in.transpose_mcast) == (2, 4, 32, False)

    # Fused TriMul in_proj+g_out dW (Mt=12, Nt=44, Kt=8192) on BH 12x10 -> 11x6 pm=2 pn=4 bw=32 tr_m=False
    cfg_in44 = ml._dw_2d_config(12, 44, 8192, 12, 10)
    assert cfg_in44.compute_with_storage_grid_size == (11, 6)
    assert (cfg_in44.per_core_M, cfg_in44.per_core_N, cfg_in44.in0_block_w, cfg_in44.transpose_mcast) == (2, 4, 32, False)

    # PairTransition fc1 dW (Mt=12, Nt=24, Kt=8192) on BH 12x10 -> prefers tr_m=False (12x6 72c, bw=32)
    cfg_fc1 = ml._dw_2d_config(12, 24, 8192, 12, 10)
    assert cfg_fc1.compute_with_storage_grid_size == (12, 6)
    assert (cfg_fc1.per_core_M, cfg_fc1.per_core_N, cfg_fc1.in0_block_w, cfg_fc1.transpose_mcast) == (2, 2, 32, False)

    # PairTransition fc2 dW (Mt=24, Nt=12, Kt=8192) on BH 12x10 -> pm=3 -> caps bw=16 on BH
    cfg_fc2 = ml._dw_2d_config(24, 12, 8192, 12, 10)
    assert cfg_fc2.compute_with_storage_grid_size == (12, 8)
    assert (cfg_fc2.per_core_M, cfg_fc2.per_core_N, cfg_fc2.in0_block_w, cfg_fc2.transpose_mcast) == (3, 1, 16, False)

    # TriMul g_out dW (Mt=12, Nt=12, Kt=8192) on BH 12x10 -> 12x6 72c, pm=2, pn=1, bw=64, tr_m=False
    cfg_sq = ml._dw_2d_config(12, 12, 8192, 12, 10)
    assert (cfg_sq.compute_with_storage_grid_size, cfg_sq.in0_block_w, cfg_sq.transpose_mcast) == ((12, 6), 64, False)

    # DW_2D eligibility: Kt>=32 and same-dtype bfloat8_b allowed, mixed bf16/bf8 rejected
    a_b8 = _FakeTensor((1024, 384), ft.bfloat8_b, ft.TILE_LAYOUT)
    b_b8 = _FakeTensor((1024, 768), ft.bfloat8_b, ft.TILE_LAYOUT)
    a_b16 = _FakeTensor((1024, 384), ft.bfloat16, ft.TILE_LAYOUT)
    assert ml.dw_2d_eligible(a_b8, b_b8, dtype=ft.float32)
    assert not ml.dw_2d_eligible(a_b8, _FakeTensor((1024, 768), ft.bfloat16, ft.TILE_LAYOUT), dtype=ft.float32)
    assert ml.dw_2d_eligible(a_b16, _FakeTensor((1024, 768), ft.bfloat16, ft.TILE_LAYOUT), dtype=ft.float32)

    # _bmm_plan attaches bmm_program_config to plan-less rank-4 batched DRAM matmuls
    sentinel = object()
    monkeypatch.setattr(ag, "bmm_program_config", lambda *a, **kw: sentinel)
    qa = _FakeTensor((4, 12, 256, 256), ft.float32, ft.TILE_LAYOUT)
    qb = _FakeTensor((4, 12, 256, 64), ft.float32, ft.TILE_LAYOUT)
    out_kw = ml._bmm_plan(qa, qb, {"dtype": ft.float32})
    assert out_kw["program_config"] is sentinel
    # Leaves calls that already have program_config or core_grid untouched
    assert ml._bmm_plan(qa, qb, {"core_grid": "existing"}).get("program_config") is None


def test_autograd_mmvjp_narrow_and_bmm_ta_block_w(monkeypatch):
    ft = _patch_ttnn(monkeypatch)

    # Narrow-K dX eligibility + direct ag._matmul(..., transpose_b=True) intercept
    v = _FakeTensor((262144, 24), ft.bfloat16, ft.TILE_LAYOUT)
    w = _FakeTensor((384, 24), ft.bfloat16, ft.TILE_LAYOUT)
    assert ag._mmvjp_dx_narrow_ok(v, w, pre=False)
    assert not ag._mmvjp_dx_narrow_ok(_FakeTensor((1024, 24), ft.bfloat16, ft.TILE_LAYOUT), w, pre=False)
    routed = []
    monkeypatch.setattr(ag, "_mmvjp_dx", lambda a, b, cfg, pre=False: routed.append((a, b, pre)) or "DX_OUT")
    assert ag._matmul(v, w, transpose_b=True, compute_kernel_config="ckc") == "DX_OUT"
    assert len(routed) == 1 and routed[0][2] is False

    # bmm_program_config picks in0_block_w=2 for TriMul dB (ta=True, 8x8x8 tiles) and 8 for forward
    fake_dev = types.SimpleNamespace(compute_with_storage_grid_size=lambda: (12, 10))
    monkeypatch.setattr(ag, "_l1_bank", lambda dev: 1_461_760)
    monkeypatch.setattr(ag._mm_generic, "tile_bytes", lambda d: 2048)
    a = _FakeTensor((4, 256, 256, 256), ft.bfloat16, ft.TILE_LAYOUT, dev=fake_dev)
    b = _FakeTensor((4, 256, 256, 256), ft.bfloat16, ft.TILE_LAYOUT, dev=fake_dev)
    cfg_fwd = ag.bmm_program_config(a, b, False, False)
    cfg_db = ag.bmm_program_config(a, b, True, False)
    assert cfg_fwd.in0_block_w == 8
    assert cfg_db.in0_block_w == 2


def test_pair_mm_no_stale_wt_cache_during_training(monkeypatch):
    ft = _patch_ttnn(monkeypatch)
    import tt_bio.tenstorrent as tt_mod
    transposes = []
    deallocs = []
    ft.transpose = lambda t, d0, d1: transposes.append(t) or ("T", len(transposes))
    ft.deallocate = lambda t: deallocs.append(t)
    ft.experimental = types.SimpleNamespace(minimal_matmul=lambda **kw: kw["weight_tensor"])
    monkeypatch.setattr(tt_mod, "lever", lambda name: name in ("pair_mm", "pair_mm_tr"))
    monkeypatch.setattr(tt_mod, "COMPUTE_GRID_MAIN", (12, 10))
    monkeypatch.setattr(tt_mod, "_mm_core_coord", lambda x, y: (x, y))
    monkeypatch.setattr(pm, "_wormhole", lambda: False)
    pm.forget()

    x = _FakeTensor((4, 256, 256, 384), ft.bfloat16, ft.TILE_LAYOUT)
    w = _FakeTensor((768, 384), ft.bfloat16, ft.TILE_LAYOUT)

    # With training params registered, transpose_b=True must recompute transpose and deallocate (never cache _WT)
    monkeypatch.setattr(ag, "_PARAMS", {id(w): w})
    r1 = pm.matmul(x, w, transpose_b=True)
    r2 = pm.matmul(x, w, transpose_b=True)
    assert r1 == ("T", 1) and r2 == ("T", 2)
    assert deallocs == [("T", 1), ("T", 2)]
    assert pm._WT == {}

    # With no training params (inference / BindCraft 2), _WT caches the transpose
    monkeypatch.setattr(ag, "_PARAMS", {})
    r3 = pm.matmul(x, w, transpose_b=True)
    r4 = pm.matmul(x, w, transpose_b=True)
    assert r3 == ("T", 3) and r4 == ("T", 3)
    assert len(deallocs) == 2
    pm.forget()


if __name__ == "__main__":
    class _MP:
        def __init__(self):
            self._undo = []
        def setattr(self, obj, name, val):
            old = getattr(obj, name)
            self._undo.append((obj, name, old))
            setattr(obj, name, val)
        def undo(self):
            for obj, name, old in reversed(self._undo):
                setattr(obj, name, old)
            self._undo.clear()

    for _fn in (
        test_pair_mm_rfd4_shapes_and_narrow_bias,
        test_pair_mm_or_linear_program_config,
        test_mm_layout_dw_2d_config_and_bmm_plan,
        test_autograd_mmvjp_narrow_and_bmm_ta_block_w,
        test_pair_mm_no_stale_wt_cache_during_training,
    ):
        _mp = _MP()
        try:
            _fn(_mp)
        finally:
            _mp.undo()
        print(f"PASS {_fn.__name__}")
    print("ALL 5 TESTS PASSED")

