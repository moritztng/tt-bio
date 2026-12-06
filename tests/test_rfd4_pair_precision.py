# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for `tt_bio.rfd4.pair_precision` and `#22+#29` TriMul BMM composition."""
from __future__ import annotations

import importlib.machinery
import sys
import types


def _assert_raises(exc_cls, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_cls:
        return
    raise AssertionError(f"expected {exc_cls.__name__}")


def _ensure_fake_ttnn(monkeypatch):
    if "ttnn" in sys.modules:
        return sys.modules["ttnn"]
    try:
        import ttnn  # noqa: F401
        return ttnn
    except ImportError:
        pass

    class _FakeFidelity:
        HiFi4 = "HiFi4"
        HiFi3 = "HiFi3"
        HiFi2 = "HiFi2"
        LoFi = "LoFi"

    class _FakeCKC:
        def __init__(
            self,
            math_fidelity="HiFi4",
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        ):
            self.math_fidelity = math_fidelity
            self.math_approx_mode = math_approx_mode
            self.fp32_dest_acc_en = fp32_dest_acc_en
            self.packer_l1_acc = packer_l1_acc

    class _FakeTensor:
        def __getitem__(self, idx):
            return self

    class _FakeTTNN(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            cls = type(name, (), {"__init__": lambda self, *a, **k: None})
            setattr(self, name, cls)
            return cls

    stub = _FakeTTNN("ttnn")
    stub.__spec__ = importlib.machinery.ModuleSpec("ttnn", None)
    stub.float32 = "f32"
    stub.bfloat16 = "bf16"
    stub.bfloat8_b = "bfp8"
    stub.bfloat4_b = "bfp4"
    stub.uint32 = "u32"
    stub.int32 = "i32"
    stub.uint16 = "u16"
    stub.TILE_LAYOUT = "TILE"
    stub.ROW_MAJOR_LAYOUT = "RM"
    stub.TILE_SIZE = 32
    stub.MathFidelity = _FakeFidelity
    stub.WormholeComputeKernelConfig = _FakeCKC
    stub.Tensor = _FakeTensor
    stub.DeviceComputeKernelConfig = object
    stub.DRAM_MEMORY_CONFIG = types.SimpleNamespace(
        buffer_type="DRAM", memory_layout="INTERLEAVED"
    )
    stub.L1_MEMORY_CONFIG = types.SimpleNamespace(
        buffer_type="L1", memory_layout="INTERLEAVED"
    )
    stub.UnaryOpType = types.SimpleNamespace(RELU="RELU", SILU="SILU", SIGMOID="SIGMOID")
    stub.CoreGrid = lambda y=1, x=1: types.SimpleNamespace(y=y, x=x)
    stub.NOC = types.SimpleNamespace(NOC_0="NOC_0", NOC_1="NOC_1")
    stub.DataFormat = types.SimpleNamespace(
        Float32="Float32", Float16_b="Float16_b", Bfp8_b="Bfp8_b"
    )
    stub.BufferType = types.SimpleNamespace(DRAM="DRAM", L1="L1")
    stub.TensorMemoryLayout = types.SimpleNamespace(INTERLEAVED="INTERLEAVED")
    monkeypatch.setitem(sys.modules, "ttnn", stub)
    import tt_bio.metal_overlay as _mo

    monkeypatch.setattr(_mo, "enable", lambda names: None)
    return stub


def _fake_tensor(ttnn, shape, dtype, buf_type=None):
    mc = types.SimpleNamespace(
        buffer_type=buf_type if buf_type is not None else ttnn.BufferType.DRAM,
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
    )
    return types.SimpleNamespace(
        shape=shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=lambda: mc
    )


def test_resolve_policy_presets_and_validation(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import pair_precision as PP

    # Legacy stock modes must NOT install hooks
    for bfp8 in ("none", "mlp", "mlp_act", "trunk", "trunk_act"):
        p = PP.resolve_policy(train_fidelity="hifi2", train_bfp8=bfp8)
        assert not p.needs_hooks
        assert p.trunk_bfp8_mode == bfp8
        assert p.trunk_fidelity == "hifi2"
        assert p.trimul_bmm == "off"

    # Extended presets activate hooks cleanly
    p_bmm = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_bmm")
    assert p_bmm.needs_hooks
    assert p_bmm.trunk_bfp8_mode == "mlp_act"
    assert p_bmm.trimul_bmm == "bfp8_hifi2"
    assert p_bmm.trimul_proj_bfp8 == "off"
    assert p_bmm.pair_trans_bfp8 == "off"

    p_bmm16 = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_bmm_bf16")
    assert p_bmm16.needs_hooks
    assert p_bmm16.trimul_bmm == "bf16"

    p_dc8 = PP.resolve_policy(
        train_fidelity="hifi2", train_bfp8="pair_bmm", trimul_bmm="bfp8_dc_hifi2"
    )
    assert p_dc8.needs_hooks
    assert p_dc8.trimul_bmm == "bfp8_dc_hifi2"

    p_pair = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair")
    assert p_pair.needs_hooks
    assert p_pair.trimul_proj_bfp8 == "w"
    assert p_pair.pair_trans_bfp8 == "w_h"
    assert p_pair.trimul_bmm == "bfp8_hifi2"

    p_wa = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_wa")
    assert p_wa.trimul_proj_bfp8 == "wa"
    assert p_wa.pair_trans_bfp8 == "wa"

    p_all = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_all")
    assert p_all.trimul_proj_bfp8 == "wa"
    assert p_all.pair_trans_bfp8 == "all"
    assert p_all.attn_go_bfp8 is True

    p_act = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_act")
    assert p_act.needs_hooks
    assert p_act.trunk_bfp8_mode == "mlp_act"
    assert p_act.trimul_bmm == "bfp8_hifi2"
    assert p_act.trimul_proj_bfp8 == "a"
    assert p_act.pair_trans_bfp8 == "a"

    p_tpb = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="trunk_pair_bmm")
    assert p_tpb.needs_hooks
    assert p_tpb.trunk_bfp8_mode == "trunk_act"
    assert p_tpb.trimul_bmm == "bfp8_hifi2"
    assert p_tpb.trimul_proj_bfp8 == "off"

    # Split forward/backward fidelity presets
    p_dw = PP.resolve_policy(train_fidelity="hifi2_dw_lofi", train_bfp8="mlp_act")
    assert p_dw.needs_hooks
    assert p_dw.trunk_fidelity == "hifi2"
    assert p_dw.bwd_dx_fidelity == "hifi2"
    assert p_dw.bwd_dw_fidelity == "lofi"

    p_dw_pact = PP.resolve_policy(train_fidelity="hifi2_dw_lofi", train_bfp8="pair_act")
    assert p_dw_pact.needs_hooks
    assert p_dw_pact.trunk_fidelity == "hifi2"
    assert p_dw_pact.bwd_dx_fidelity == "hifi2"
    assert p_dw_pact.bwd_dw_fidelity == "lofi"
    assert p_dw_pact.trimul_proj_bfp8 == "a"
    assert p_dw_pact.pair_trans_bfp8 == "a"

    p_bwd = PP.resolve_policy(train_fidelity="hifi2_bwd_lofi", train_bfp8="mlp_act")
    assert p_bwd.bwd_dx_fidelity == "lofi"
    assert p_bwd.bwd_dw_fidelity == "lofi"

    p_pl = PP.resolve_policy(train_fidelity="hifi2_pair_lofi", train_bfp8="mlp_act")
    assert p_pl.pair_bwd_dx_fidelity == "lofi"
    assert p_pl.pair_bwd_dw_fidelity == "lofi"
    assert p_pl.bwd_dx_fidelity == "hifi2"

    p_b8l = PP.resolve_policy(train_fidelity="hifi2_bfp8_lofi", train_bfp8="pair_bmm")
    assert p_b8l.bfp8_pair_lofi is True

    _assert_raises(ValueError, PP.resolve_policy, train_fidelity="bogus")
    _assert_raises(ValueError, PP.resolve_policy, train_bfp8="bogus")
    _assert_raises(ValueError, PP.resolve_policy, trimul_bmm="bogus")


def test_select_ckc_fp32_guard_and_bfp8_pair_lofi(monkeypatch):
    ttnn = _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import pair_precision as PP

    ckc_h4 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4)
    a16 = _fake_tensor(ttnn, (262144, 384), ttnn.bfloat16)
    b8 = _fake_tensor(ttnn, (384, 1024), ttnn.bfloat8_b)
    a8 = _fake_tensor(ttnn, (262144, 384), ttnn.bfloat8_b)
    af32 = _fake_tensor(ttnn, (262144, 384), ttnn.float32)

    # fp32 operand MUST NEVER be downgraded
    assert PP._has_fp32(af32, a16) is True
    assert PP._select_ckc(ckc_h4, af32, a16, fid="lofi", bfp8_pair_lofi=True) is ckc_h4

    # bfp8_pair_lofi only fires when BOTH operands are bfloat8_b
    c_mixed = PP._select_ckc(ckc_h4, a16, b8, fid="hifi2", bfp8_pair_lofi=True)
    assert c_mixed.math_fidelity == ttnn.MathFidelity.HiFi2
    c_both8 = PP._select_ckc(ckc_h4, a8, b8, fid="hifi2", bfp8_pair_lofi=True)
    assert c_both8.math_fidelity == ttnn.MathFidelity.LoFi


def test_trimul_bmm_fused_v2_composition_eligibility(monkeypatch):
    ttnn = _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import trimul_bmm_fused as TBF

    monkeypatch.setattr(TBF, "ENABLED", True)
    # #29 trimul_in_proj_gout produces [B, N, N, 4*C + Cz] = [4, 256, 256, 1408]
    gp_gout = _fake_tensor(ttnn, (4, 256, 256, 1408), ttnn.bfloat16)
    mask_ok = _fake_tensor(ttnn, (4, 256, 256), ttnn.bfloat16)
    mask_bad_shape = _fake_tensor(ttnn, (1, 256, 256), ttnn.bfloat16)
    mask_bad_dt = _fake_tensor(ttnn, (4, 256, 256), ttnn.bfloat8_b)
    assert TBF.eligible_pack_bfp8(gp_gout, 256) is True
    assert TBF.eligible_pack_bfp8_mask(gp_gout, mask_ok) is True
    assert TBF.eligible_pack_bfp8(gp_gout, 256, mask=mask_ok) is True
    assert TBF.eligible_pack_bfp8_mask(gp_gout, mask_bad_shape) is False
    assert TBF.eligible_pack_bfp8_mask(gp_gout, mask_bad_dt) is False
    assert TBF.eligible_pack_bfp8(gp_gout, 256, mask=mask_bad_shape) is False

    # Mixed dc=bf16 (direct from #29 trimul_back_ln_bw) + a,b=bfp8 must be eligible
    dc16 = _fake_tensor(ttnn, (4, 256, 256, 256), ttnn.bfloat16)
    a8 = _fake_tensor(ttnn, (4, 256, 256, 256), ttnn.bfloat8_b)
    b8 = _fake_tensor(ttnn, (4, 256, 256, 256), ttnn.bfloat8_b)
    assert TBF.eligible_bmm_bwd(dc16, a8, b8, incoming=False, out_dtype=ttnn.bfloat16) is True
    assert TBF.eligible_bmm_bwd(dc16, a8, b8, incoming=True, out_dtype=ttnn.bfloat16) is True
    # Mismatched a vs b dtypes still declined
    assert TBF.eligible_bmm_bwd(dc16, dc16, b8, incoming=False) is False


def test_hooked_matmul_precasts_mixed_bfp8_dw_before_dw2d(monkeypatch):
    ttnn = _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import pair_precision as PP

    seen = []
    freed = []
    monkeypatch.setattr(PP.ttnn, "typecast", lambda t, dt: _fake_tensor(PP.ttnn, t.shape, dt), raising=False)
    monkeypatch.setattr(PP.ttnn, "deallocate", lambda t: freed.append(t), raising=False)

    def _orig_mm(a, b, **kw):
        seen.append((a.dtype, b.dtype, kw.get("compute_kernel_config")))
        return "ok"

    _, _, h_mm, _ = PP._make_autograd_hooks(lambda *a, **k: None, lambda *a, **k: None, _orig_mm, lambda *a, **k: None)
    a8 = _fake_tensor(ttnn, (262144, 384), ttnn.bfloat8_b)
    b16 = _fake_tensor(ttnn, (262144, 1408), ttnn.bfloat16)
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2)

    PP.reset_stats()
    pol = PP.resolve_policy(train_fidelity="hifi2_dw_lofi", train_bfp8="pair_wa")
    monkeypatch.setattr(PP, "_ACTIVE_POLICY", pol)
    res = h_mm(a8, b16, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=ckc)
    assert res == "ok"
    assert len(seen) == 1
    assert seen[0][0] == ttnn.bfloat8_b and seen[0][1] == ttnn.bfloat8_b
    assert seen[0][2].math_fidelity == ttnn.MathFidelity.LoFi
    assert len(freed) == 1
    assert PP.STATS["dw_mixed_bfp8_fixed"] == 1
    assert PP.STATS["bw_dw_override"] == 1


def test_precision_scope_install_and_clean_restore(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio import autograd as ag
    from tt_bio import taped_ttnn as TT
    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import pair_precision as PP
    from tt_bio.rfd4 import pair_transition as PT
    from tt_bio.rfd4 import trunk as TR
    from tt_bio.rfd4 import trunk_ckpt as TC

    ttnn = PP.ttnn
    PP.uninstall()
    orig_ln = ttnn.layer_norm
    orig_mul = T.TriangleMultiplication._multiply
    orig_init = T.TriangleMultiplication.__init__
    orig_gp = T.TriangleMultiplication._gp_in_chunks
    orig_attn = TR.PairBiasAttention.__init__
    orig_pt = PT.pair_transition
    orig_cpt = TC.compressed_pair_transition
    orig_ctt = TC.compact_trimul_tape
    orig_dx = ag._mmvjp_dx
    orig_dw = ag._mmvjp_dw
    orig_mm = ag._matmul
    orig_tt_mm = TT._matmul
    orig_cg = ag.Tensor.closure_grad

    pol = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_bmm")
    with PP.precision_scope(pol):
        assert PP.active_policy() == pol
        assert T.TriangleMultiplication._multiply is not orig_mul
        assert T.TriangleMultiplication.__init__ is not orig_init
        assert TC.compressed_pair_transition is not orig_cpt
        assert TC.compact_trimul_tape is not orig_ctt
        assert ag._mmvjp_dx is not orig_dx
        assert ag._matmul is not orig_mm
        assert TT._matmul is ag._matmul
        assert ag.Tensor.closure_grad is not orig_cg

    assert PP.active_policy() is None
    assert ttnn.layer_norm is orig_ln
    assert T.TriangleMultiplication._multiply is orig_mul
    assert T.TriangleMultiplication.__init__ is orig_init
    assert T.TriangleMultiplication._gp_in_chunks is orig_gp
    assert TR.PairBiasAttention.__init__ is orig_attn
    assert PT.pair_transition is orig_pt
    assert TC.compressed_pair_transition is orig_cpt
    assert TC.compact_trimul_tape is orig_ctt
    assert ag._mmvjp_dx is orig_dx
    assert ag._mmvjp_dw is orig_dw
    assert ag._matmul is orig_mm
    assert TT._matmul is orig_tt_mm
    assert ag.Tensor.closure_grad is orig_cg


def test_fast_ln_bf16_hook_dispatch_and_restore(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import ln_fwd_fused as LNF
    from tt_bio.rfd4 import pair_precision as PP

    ttnn = PP.ttnn
    PP.uninstall()
    calls = []

    def _orig_ln(x, *a, **k):
        calls.append(("orig", tuple(x.shape)))
        return "orig"

    def _fake_fused(x, **k):
        calls.append(("fused", tuple(x.shape), k.get("out_dtype")))
        return "fused"

    class _MockTT:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype
            self.layout = ttnn.TILE_LAYOUT
            self._mc = types.SimpleNamespace(
                buffer_type=ttnn.BufferType.DRAM,
                memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
            )

        def memory_config(self):
            return self._mc

    monkeypatch.setattr(ttnn, "Tensor", _MockTT, raising=False)
    monkeypatch.setattr(ttnn, "layer_norm", _orig_ln, raising=False)
    monkeypatch.setattr(LNF, "LN_FWD_FUSED", True)
    monkeypatch.setattr(LNF, "eligible_ln_fwd", lambda *a, **k: True)
    monkeypatch.setattr(LNF, "ln_fwd_fused", _fake_fused)

    x_big = _MockTT((4, 256, 256, 384), ttnn.bfloat16)
    x_small = _MockTT((1, 256, 256, 384), ttnn.bfloat16)
    x_tok = _MockTT((4, 256, 768), ttnn.bfloat16)

    PP.reset_stats()
    pol_default = PP.resolve_policy(train_fidelity="hifi4", train_bfp8="none")
    with PP.precision_scope(pol_default):
        assert PP.active_policy() is None
        assert ttnn.layer_norm(x_big, epsilon=1e-5) == "fused"
        assert ttnn.layer_norm(x_small, epsilon=1e-5) == "orig"
        assert ttnn.layer_norm(x_tok, epsilon=1e-5) == "orig"
        assert ttnn.layer_norm(x_big, residual_input_tensor=x_big, epsilon=1e-5) == "orig"
    assert ttnn.layer_norm is _orig_ln
    assert PP.STATS["ln_fwd_bf16"] == 1
    assert calls == [
        ("fused", (4, 256, 256, 384), ttnn.bfloat16),
        ("orig", (1, 256, 256, 384)),
        ("orig", (4, 256, 768)),
        ("orig", (4, 256, 256, 384)),
    ]


def test_compact_trimul_tape_hook_evicts_bfp8_in_norm_and_xw(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio import autograd as ag
    from tt_bio import trimul_fused as TF
    from tt_bio.rfd4 import pair_precision as PP

    ttnn = PP.ttnn

    class _Buf:
        def __init__(self, name, shape, dtype):
            self.name = name
            self.shape = shape
            self.dtype = dtype
            self.layout = ttnn.TILE_LAYOUT
            self.alive = True
            self._mc = types.SimpleNamespace(
                buffer_type=ttnn.BufferType.DRAM,
                memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
            )

        def is_allocated(self):
            return self.alive

        def memory_config(self):
            return self._mc

    events = []
    monkeypatch.setattr(ttnn, "deallocate", lambda v: (setattr(v, "alive", False), events.append(("free", v.name))), raising=False)
    monkeypatch.setattr(ttnn, "clone", lambda v: (events.append(("clone", v.name)), _Buf(v.name + "_reloc", v.shape, v.dtype))[1], raising=False)
    monkeypatch.setattr(PP, "_fast_ln_bfp8_raw", lambda zv, w, b, eps, ckc: (events.append(("recomp_ln_bfp8", zv.name)), _Buf("xn_recomp", zv.shape, ttnn.bfloat8_b))[1])
    monkeypatch.setattr(TF, "trimul_in_proj_gout", lambda xv, wg, wo, ckc, mc, dtype=None: (events.append(("recomp_xw", xv.dtype)), _Buf("xw_recomp", (4, 256, 256, 1408), ttnn.bfloat16))[1])

    zb = ag.Tensor(_Buf("zb", (4, 256, 256, 384), ttnn.bfloat16), requires_grad=True)
    w_gp = ag.Tensor(_Buf("w_gp", (384, 1024), ttnn.bfloat16), requires_grad=True)
    w_go = ag.Tensor(_Buf("w_go", (384, 384), ttnn.bfloat16), requires_grad=True)
    w_op = ag.Tensor(_Buf("w_op", (256, 384), ttnn.bfloat16), requires_grad=True)

    def _mk_node(val, parents, qual):
        t = ag.Tensor(val, requires_grad=True)
        def _fn(g):
            events.append(("bw", qual, t.value.name, [p.value.alive for p in parents]))
        _fn.__qualname__ = qual
        t.node = types.SimpleNamespace(parents=parents, fn=_fn)
        t.evictable = True
        return t

    xn = _mk_node(_Buf("xn", (4, 256, 256, 384), ttnn.bfloat8_b), [zb], "_layer_norm_bw")
    xw = _mk_node(_Buf("xw", (4, 256, 256, 1408), ttnn.bfloat16), [xn, w_gp, w_go], "_k_trimul_in_proj_gout.bw")
    xc = _mk_node(_Buf("xc", (4, 256, 256, 256), ttnn.bfloat16), [xw], "_run_trimul_bmm_cycle.bw")
    xc.node.fn._trimul_cycle_compact = lambda sms=None: (2, 200)
    xnorm = _mk_node(_Buf("xnorm", (4, 256, 256, 256), ttnn.bfloat16), [xc], "_k_trimul_back_ln.bw")
    pout = _mk_node(_Buf("pout", (4, 256, 256, 384), ttnn.bfloat16), [xnorm, w_op], "_taped_linear.bw")
    u = _mk_node(_Buf("u", (4, 256, 256, 384), ttnn.bfloat16), [pout, xw], "_k_trimul_out_gate.bw")

    tri_mod = types.SimpleNamespace(
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2),
        in_norm_weight=_Buf("in_w", (1, 384), ttnn.bfloat16),
        in_norm_bias=_Buf("in_b", (1, 384), ttnn.bfloat16),
    )

    orig_calls = []
    def _fake_orig(u_, zb_, tm_, pm_, **kw):
        orig_calls.append(kw)
        return {"evicted": 4, "compressed": 0, "saved_bytes": 100}

    PP.reset_stats()
    pol = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_act")
    monkeypatch.setattr(PP, "_ACTIVE_POLICY", pol)
    hooked = PP._make_compact_trimul_tape_hook(_fake_orig)
    st = hooked(u, zb, tri_mod, None, evict_mask=15, compress_xw=False, compress_x=False)
    assert st["evicted"] == 6
    assert PP.STATS["trimul_compact_bfp8_in_norm"] == 1
    assert not xn.value.alive
    assert not xw.value.alive
    assert xc.value.name == "xc_reloc" and xc.value.alive

    # Simulate reverse-topological backward: u -> xc -> xw
    u.node.fn(None)
    assert xw.value.alive and xn.value.alive
    xc.node.fn(None)
    assert not xw.value.alive  # freed after last reader (u, xc)
    assert xn.value.alive      # kept alive for inproj_node
    xw.node.fn(None)
    assert not xn.value.alive  # freed after inproj_node
    assert events.count(("recomp_ln_bfp8", "zb")) == 1
    assert events.count(("recomp_xw", ttnn.bfloat8_b)) == 1


if __name__ == "__main__":
    import os
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    class _MiniMP:
        def __init__(self):
            self._undo = []
        def setattr(self, obj, name, val, raising=True):
            existed = hasattr(obj, name)
            old = getattr(obj, name, None)
            setattr(obj, name, val)
            self._undo.append((obj, name, existed, old))
        def setitem(self, mapping, key, val):
            existed = key in mapping
            old = mapping.get(key)
            mapping[key] = val
            self._undo.append((mapping, key, existed, old, "item"))
        def undo(self):
            for rec in reversed(self._undo):
                if len(rec) == 5:
                    m, k, ex, old, _ = rec
                    if ex:
                        m[k] = old
                    else:
                        m.pop(k, None)
                else:
                    obj, name, ex, old = rec
                    if ex:
                        setattr(obj, name, old)
                    else:
                        delattr(obj, name)

    for _fn in (
        test_resolve_policy_presets_and_validation,
        test_select_ckc_fp32_guard_and_bfp8_pair_lofi,
        test_trimul_bmm_fused_v2_composition_eligibility,
        test_hooked_matmul_precasts_mixed_bfp8_dw_before_dw2d,
        test_precision_scope_install_and_clean_restore,
        test_fast_ln_bf16_hook_dispatch_and_restore,
        test_compact_trimul_tape_hook_evicts_bfp8_in_norm_and_xw,
    ):
        _mp = _MiniMP()
        try:
            _fn(_mp)
            print(f"PASS {_fn.__name__}")
        finally:
            _mp.undo()
    print("ALL 7 PASSED")
