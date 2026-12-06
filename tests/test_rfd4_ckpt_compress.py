"""CPU unit tests for RFD4 pair checkpoint planning, sublayer scheduling, and TraceScratch auto-hole."""
from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_parse_pair_ckpt_spec_defaults_and_explicit(monkeypatch):
    from tt_bio.rfd4.trunk_ckpt import PairCkptPlan, is_low_watermark, parse_pair_ckpt_spec, set_low_watermark

    monkeypatch.delenv("TT_BIO_PAIR_CKPT", raising=False)

    # mbs=4 default: pure-bf16 multi-tier live scheduling (all 7 PairTransitions rzn=1 + all 14 TriMuls live)
    p4 = parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=4)
    assert isinstance(p4, PairCkptPlan)
    assert p4.split_pu is True
    assert p4.pair_full_groups == 0
    assert p4.biases_live is True
    assert p4.write_live is True
    assert p4.trans_live == 7
    assert p4.tri_live == 14
    assert p4.compress_trans is False
    assert p4.compress_tri is False
    assert p4.recompute_zn is True
    assert p4.compact_tri is True
    assert p4.tri_evict_mask == 15
    assert p4.tri_raw_live == 4
    assert p4.tri_xw_live == 0
    assert p4.mlp_act_tri_raw_live == 5
    assert p4.mlp_act_tri_xw_live == 0
    assert p4.bmm_bfp8_tri_raw_live == 5
    assert p4.bmm_bfp8_trans_keep_zn == 2

    # mbs=6 & mbs=8 defaults: full group checkpointing + nested sublayer-split PairUpdate recompute
    p6 = parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=6)
    assert p6.pair_full_groups == 8
    assert p6.split_full_groups is True
    assert p6.tri_live == 0

    p8 = parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=8)
    assert p8.pair_full_groups == 8
    assert p8.split_full_groups is True

    # pair:K preserves pair_full_groups=K
    pk = parse_pair_ckpt_spec("pair:3", n_groups=8, n_pu=7, micro_bs=4)
    assert pk.pair_full_groups == 3
    assert pk.split_pu is True

    # Explicit key=value spec (including rzn, ctrimb, ctriskipln)
    pe = parse_pair_ckpt_spec(
        "pair:biases=1,write=0,trans=5,tri=6,ctrans=1,ctri=1,splitfull=1,rzn=1,ctrimb=512,ctriskipln=1",
        n_groups=8, n_pu=7, micro_bs=4,
    )
    assert pe.biases_live is True
    assert pe.write_live is False
    assert pe.trans_live == 5
    assert pe.tri_live == 6
    assert pe.compress_trans is True
    assert pe.compress_tri is True
    assert pe.split_full_groups is True
    assert pe.recompute_zn is True
    assert pe.tri_compress_min_mb == 512
    assert pe.tri_compress_skip_ln is True

    # Bare token flags for rzn / ctriskipln
    pb = parse_pair_ckpt_spec("pair:rzn,ctriskipln", n_groups=8, n_pu=7, micro_bs=4)
    assert pb.recompute_zn is True
    assert pb.tri_compress_skip_ln is True

    # Tiered TriMul compaction tokens (Tier 0 raw / Tier 1 custom mask / Tier 2 x-only + trans_keep_zn)
    pt = parse_pair_ckpt_spec(
        "pair:split,biases,write,ctrans=0,rzn=1,tzn=3,trans=7,tri=14,cmptri=1,trievict=15,tri1evict=9,triraw=4,trixw=2,ctrixw=0,ctrix=0",
        n_groups=8, n_pu=7, micro_bs=4,
    )
    assert pt.trans_live == 7
    assert pt.tri_live == 14
    assert pt.compress_trans is False
    assert pt.recompute_zn is True
    assert pt.trans_keep_zn == 3
    assert pt.compact_tri is True
    assert pt.tri_evict_mask == 15
    assert pt.tri_tier1_evict_mask == 9
    assert pt.tri_raw_live == 4
    assert pt.tri_xw_live == 2
    assert pt.compress_tri_xw is False
    assert pt.compress_tri_x is False

    # pair:K inherits tiered compaction fields from TT_BIO_PAIR_CKPT
    monkeypatch.setenv("TT_BIO_PAIR_CKPT", "split,biases,write,ctrans=0,rzn=1,trans=7,tri=14,cmptri=1,trievict=15,triraw=3,trixw=2")
    pk_env = parse_pair_ckpt_spec("pair:2", n_groups=8, n_pu=7, micro_bs=4)
    assert pk_env.pair_full_groups == 2
    assert pk_env.tri_live == 14
    assert pk_env.tri_evict_mask == 15
    assert pk_env.tri_raw_live == 3
    assert pk_env.tri_xw_live == 2
    monkeypatch.delenv("TT_BIO_PAIR_CKPT", raising=False)

    # Low-watermark toggle
    assert is_low_watermark() is False
    set_low_watermark(True)
    assert is_low_watermark() is True
    set_low_watermark(False)
    assert is_low_watermark() is False

    # Legacy opt-out returns None so trunk.py runs the original monolithic pair loop
    monkeypatch.setenv("TT_BIO_PAIR_CKPT", "legacy")
    assert parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=4) is None

    with pytest.raises(ValueError):
        parse_pair_ckpt_spec("pair:bogus=1", n_groups=8, n_pu=7, micro_bs=4)


def test_spmd_tracer_auto_hole_sizing(monkeypatch):
    import sys
    import types
    from tt_bio.train.spmd_trace import SPMDMeshTracer

    fake_ttnn = types.SimpleNamespace(
        BufferType=types.SimpleNamespace(DRAM="DRAM"),
        get_memory_view=lambda dev, bt: types.SimpleNamespace(
            total_bytes_free_per_bank=2518 << 20,
            largest_contiguous_bytes_free_per_bank=2518 << 20,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    # Default 1850 MiB/bank at mbs=4 expands up to 2400 MiB/bank (2518 - 160 = 2358 -> 2352 MiB/bank)
    tr4 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    assert tr4._head_hole_per_bank == 32 << 20
    tr4._tune_hole_for_win_pair(SimpleNamespace(shape=(4, 256, 256, 384)))
    assert tr4.hole_per_bank == 2352 << 20

    # High free DRAM caps cleanly at 2400 MiB/bank
    fake_ttnn_hi = types.SimpleNamespace(
        BufferType=types.SimpleNamespace(DRAM="DRAM"),
        get_memory_view=lambda dev, bt: types.SimpleNamespace(
            total_bytes_free_per_bank=2650 << 20,
            largest_contiguous_bytes_free_per_bank=2650 << 20,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn_hi)
    tr4_cap = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    tr4_cap._tune_hole_for_win_pair(SimpleNamespace(shape=(4, 256, 256, 384)))
    assert tr4_cap.hole_per_bank == 2400 << 20
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    # Default at mbs=6 leaves >= 768 MiB/bank outside -> cap 1664 MiB/bank
    tr6 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    tr6._tune_hole_for_win_pair(SimpleNamespace(shape=(6, 256, 256, 384)))
    assert tr6.hole_per_bank == 1664 << 20

    # Default at mbs=8 leaves >= 896 MiB/bank outside -> cap 1536 MiB/bank
    tr8 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    tr8._tune_hole_for_win_pair(SimpleNamespace(shape=(8, 256, 256, 384)))
    assert tr8.hole_per_bank == 1536 << 20

    # Explicit user --trace-hole-mib is never overridden
    tr_exp = SPMDMeshTracer(object(), enabled=True, hole_per_bank=2048 << 20)
    tr_exp._tune_hole_for_win_pair(SimpleNamespace(shape=(4, 256, 256, 384)))
    assert tr_exp.hole_per_bank == 2048 << 20

    # mbs=1 untouched
    tr1 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1600 << 20)
    tr1._tune_hole_for_win_pair(SimpleNamespace(shape=(1, 256, 256, 384)))
    assert tr1.hole_per_bank == 1600 << 20

    # Non-64-MiB-multiple lcf_pb (e.g. 1940 MiB -> 1936 MiB) matches TraceScratch(chunk=16 MiB)
    fake_ttnn_1940 = types.SimpleNamespace(
        BufferType=types.SimpleNamespace(DRAM="DRAM"),
        get_memory_view=lambda dev, bt: types.SimpleNamespace(
            total_bytes_free_per_bank=2400 << 20,
            largest_contiguous_bytes_free_per_bank=1940 << 20,
            num_banks=8,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn_1940)
    tr_1940 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    tr_1940._tune_hole_for_win_pair(SimpleNamespace(shape=(4, 256, 256, 384)))
    assert tr_1940.hole_per_bank == 1936 << 20
    assert tr_1940.hole_per_bank % (16 << 20) == 0

    seen_chunks = []

    class _RecScratch:
        CHUNK = 64 << 20

        def __init__(self, dev, *, chunk=None):
            self.CHUNK = int(chunk) if chunk is not None else type(self).CHUNK
            seen_chunks.append(self.CHUNK)

    fake_tt = types.SimpleNamespace(TraceScratch=_RecScratch)
    monkeypatch.setitem(sys.modules, "tt_bio.tenstorrent", fake_tt)
    sc16 = tr_1940._get_scratch()
    assert seen_chunks == [16 << 20]
    assert sc16.CHUNK == 16 << 20
    assert -(-tr_1940.hole_per_bank // sc16.CHUNK) * sc16.CHUNK == 1936 << 20


def test_dram_compact_threshold_mesh_device_fallback(monkeypatch):
    import sys
    import types
    from tt_bio.train.spmd_trace import dram_compact_threshold_bytes

    # MeshDevice has no get_dram_statistics -> must fall back to ttnn.get_memory_view
    fake_ttnn = types.SimpleNamespace(
        BufferType=types.SimpleNamespace(DRAM="DRAM"),
        get_memory_view=lambda dev, bt: types.SimpleNamespace(
            total_bytes_allocated_per_bank=400 << 20,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    mesh_dev = SimpleNamespace()  # no get_dram_statistics
    assert dram_compact_threshold_bytes(mesh_dev, margin_mib=64) == (464 << 20)
    assert dram_compact_threshold_bytes(None) is None


def test_clear_capture_grads_clears_aborted_leaf_grads(monkeypatch):
    import sys
    import types
    from tt_bio.train.spmd_trace import _clear_capture_grads

    dealloced = []

    class FakeDevTensor:
        def __init__(self, tag):
            self.tag = tag
            self.alive = True

        def is_allocated(self):
            return self.alive

    def fake_dealloc(t):
        t.alive = False
        dealloced.append(t.tag)

    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(deallocate=fake_dealloc))

    g_w0 = FakeDevTensor("w0_grad")
    g_s = FakeDevTensor("s_grad")
    g_z = FakeDevTensor("z_grad")
    g_c0 = FakeDevTensor("c0_grad")
    out_s = FakeDevTensor("s_c")
    out_z = FakeDevTensor("z_c")

    leaf_w0 = SimpleNamespace(grad=g_w0)
    leaf_w1 = SimpleNamespace(grad=None)
    fake_ag = types.SimpleNamespace(parameter_for=lambda h: {"w0": leaf_w0, "w1": leaf_w1}.get(h))
    monkeypatch.setitem(sys.modules, "tt_bio.autograd", fake_ag)
    import tt_bio
    monkeypatch.setattr(tt_bio, "autograd", fake_ag, raising=False)

    dfolds = SimpleNamespace(specs=[SimpleNamespace(handle="w0"), SimpleNamespace(handle="w1")])
    s_leaf = SimpleNamespace(grad=g_s)
    z_leaf = SimpleNamespace(grad=g_z)
    c0_leaf = SimpleNamespace(grad=g_c0)
    held = {
        "s_leaf": s_leaf,
        "z_leaf": z_leaf,
        "c_leaves": [c0_leaf],
        "s_c": SimpleNamespace(value=out_s),
        "z_c": SimpleNamespace(value=out_z),
    }

    _clear_capture_grads(dfolds, held)

    assert leaf_w0.grad is None
    assert s_leaf.grad is None
    assert z_leaf.grad is None
    assert c0_leaf.grad is None
    assert set(dealloced) == {"w0_grad", "s_grad", "z_grad", "c0_grad", "s_c", "z_c"}


def test_compact_high_dram_dict_relocates_descending(monkeypatch):
    import sys
    import types
    from tt_bio.train.spmd_trace import (
        compact_high_dram_dict,
        compact_high_dram_tensor,
        dram_compact_threshold_bytes,
    )

    MiB = 1 << 20
    cloned_order = []
    dealloced = []
    next_low_addr = [590 * MiB]

    class FakeTensor:
        def __init__(self, tag, addr):
            self.tag = tag
            self._addr = addr
            self.alive = True

        def buffer_address(self):
            return self._addr

        def is_allocated(self):
            return self.alive

    def fake_clone(t):
        cloned_order.append(t.tag)
        addr = next_low_addr[0]
        next_low_addr[0] += 1 * MiB
        return FakeTensor(t.tag + "_low", addr)

    def fake_dealloc(t):
        t.alive = False
        dealloced.append(t.tag)

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        types.SimpleNamespace(clone=fake_clone, deallocate=fake_dealloc),
    )
    fake_dev = SimpleNamespace(
        get_dram_statistics=lambda: SimpleNamespace(total_allocated_bytes=8 * 580 * MiB),
        num_dram_channels=lambda: 8,
    )

    thr = dram_compact_threshold_bytes(fake_dev)
    assert thr == (580 + 64) * MiB

    d = {
        "low": FakeTensor("low", 500 * MiB),
        "mid_high": FakeTensor("mid_high", 850 * MiB),
        "top_high": FakeTensor("top_high", 1315 * MiB),
    }
    moved = compact_high_dram_dict(fake_dev, d)
    assert moved == 2
    assert cloned_order == ["top_high", "mid_high"]
    assert d["low"].tag == "low"
    assert d["top_high"].tag == "top_high_low"
    assert d["mid_high"].tag == "mid_high_low"
    assert set(dealloced) == {"top_high", "mid_high"}

    dz = FakeTensor("dz", 888 * MiB)
    dz2 = compact_high_dram_tensor(fake_dev, dz, threshold=thr)
    assert dz2.tag == "dz_low"
    assert "dz" in dealloced


def test_prefetch_compute_binds_extract_cand_score_meta_before_use():
    import ast
    import inspect
    from tt_bio.train.spmd_trace import SPMDPrefetcher

    src = inspect.getsource(SPMDPrefetcher._compute)
    # Remove leading indentation before parsing
    import textwrap
    tree = ast.parse(textwrap.dedent(src))
    fn = tree.body[0]
    import_lines = [
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.ImportFrom)
        and any(a.name == "extract_cand_score_meta" for a in node.names)
    ]
    use_lines = [
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Name) and node.id == "extract_cand_score_meta"
    ]
    assert len(import_lines) == 1
    assert all(import_lines[0] < u for u in use_lines)


def test_unpin_ckpt_out(monkeypatch):
    import sys
    import types
    from tt_bio.rfd4.trunk_ckpt import _unpin_ckpt_out

    class _FakeTensor:
        def __init__(self, pinned: bool = True):
            self.pinned = pinned

    import tt_bio
    fake_ag = types.SimpleNamespace(Tensor=_FakeTensor)
    monkeypatch.setitem(sys.modules, "tt_bio.autograd", fake_ag)
    monkeypatch.setattr(tt_bio, "autograd", fake_ag, raising=False)

    t_single = _FakeTensor(True)
    assert _unpin_ckpt_out(t_single) is t_single
    assert t_single.pinned is False

    t1, t2 = _FakeTensor(True), _FakeTensor(True)
    out = _unpin_ckpt_out((t1, None, t2))
    assert out == (t1, None, t2)
    assert t1.pinned is False
    assert t2.pinned is False


def test_run_pass_pair_plan_mlp_act_dict_override(monkeypatch):
    """Verify mlp_act overrides resolve properly when trunk.pair_updates is a dict."""
    import sys
    import types
    from tt_bio.rfd4 import trunk_ckpt as tc

    fake_ttnn = types.SimpleNamespace(
        bfloat8_b="bfp8",
        bfloat16="bf16",
        multiply=lambda a, b: a,
        deallocate=lambda x: None,
    )
    seen_plans = []

    def fake_run_pu(pu, s, z, zb, *, plan, **kw):
        seen_plans.append(plan)
        return z, zb

    fake_trunk_mod = types.SimpleNamespace(
        ttnn=fake_ttnn,
        BIAS_Z8=False,
        CARRY_LOW=False,
        _as=lambda x, dt: x,
    )
    fake_ops = types.SimpleNamespace(taping=lambda: False)
    import tt_bio.rfd4 as _rfd4_pkg
    monkeypatch.setitem(sys.modules, "tt_bio.rfd4.trunk", fake_trunk_mod)
    monkeypatch.setattr(_rfd4_pkg, "trunk", fake_trunk_mod, raising=False)
    monkeypatch.setitem(sys.modules, "tt_bio.ops", fake_ops)
    monkeypatch.setattr(tc, "ttnn", types.SimpleNamespace(deallocate=lambda t: None))
    monkeypatch.setattr(tc, "run_pair_update_plan", fake_run_pu)

    pu0 = SimpleNamespace(tr_hidden_dtype="bfp8")
    fake_trunk = SimpleNamespace(
        bias_groups=[[0]],
        pair_updates={0: pu0},
        blocks=[lambda s, zb, cond, mask, bm, rm, cn=None, bias=None, low=None, carry=False: s],
        head_dim=32,
        dtype="bf16",
        _ran=(0, 0),
        _group_biases=lambda k, zb, ms: [None],
    )
    z_dummy = SimpleNamespace(shape=[4, 256, 256, 384], dtype="bf16")
    plan = tc.PairCkptPlan(
        split_pu=True,
        biases_live=True,
        write_live=True,
        trans_live=7,
        tri_live=14,
        compress_trans=False,
        recompute_zn=True,
        compact_tri=True,
        tri_evict_mask=15,
        tri_raw_live=2,
        tri_xw_live=0,
        mlp_act_tri_raw_live=3,
        mlp_act_tri_xw_live=1,
    )
    tc.run_pass_pair_plan(
        fake_trunk, "s", z_dummy, None, None, (None, None, None, None, None, None), z_dummy, plan
    )
    assert len(seen_plans) == 1
    assert seen_plans[0].tri_raw_live == 3
    assert seen_plans[0].tri_xw_live == 1
    assert seen_plans[0].tri_evict_mask == 15


def test_compact_trimul_tape_tier1_and_tier2_device():
    """Device test: verify Tier-1 (evict=7) and Tier-2 (evict=15) DRAM savings, cosine >= 0.9999, 0 leak."""
    import os

    if not os.path.exists("/dev/tenstorrent/0"):
        pytest.skip("No Tenstorrent device available")
    torch = pytest.importorskip("torch")
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import autograd as ag, taped_ttnn, tenstorrent as T
    from tt_bio.rfd4.trunk_ckpt import compact_trimul_tape

    dev = T.get_device()
    torch.manual_seed(42)
    B, N, Cz, Ct = 2, 128, 384, 256
    mc = ttnn.DRAM_MEMORY_CONFIG
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    w = {
        "norm_in.weight": torch.ones(Cz),
        "norm_in.bias": torch.zeros(Cz),
        "norm_out.weight": torch.ones(Ct),
        "norm_out.bias": torch.zeros(Ct),
        "p_in.weight": torch.randn(2 * Ct, Cz) * 0.02,
        "g_in.weight": torch.randn(2 * Ct, Cz) * 0.02,
        "p_out.weight": torch.randn(Cz, Ct) * 0.02,
        "g_out.weight": torch.randn(Cz, Cz) * 0.02,
    }
    tri = T.TriangleMultiplication(False, T.WeightScope(w), ckc)
    params = {}
    for k in (
        "in_norm_weight", "in_norm_bias", "p_in_weight", "g_in_weight",
        "out_norm_weight", "out_norm_bias", "out_p_weight", "g_out_weight",
    ):
        v = getattr(tri, k)
        if v is not None:
            p = ag.parameter(v)
            setattr(tri, k, p)
            params[k] = p
    zb_pt = torch.randn(B, N, N, Cz, dtype=torch.bfloat16)
    g_pt = torch.randn(B, N, N, Cz, dtype=torch.bfloat16)
    mask_v = ttnn.from_torch(
        torch.ones(B, N, N, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc,
    )

    def _run(evict_mask):
        zb_v = ttnn.from_torch(zb_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        g_v = ttnn.from_torch(g_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        zb = ag.Tensor(zb_v, requires_grad=True)
        for p in params.values():
            p.grad = None
        stats = None
        with taped_ttnn.tape():
            u = tri(zb, mask_v)
            ag.release_dead([u], [zb])
            if evict_mask is not None:
                stats = compact_trimul_tape(u, zb, tri, mask_v, evict_mask=evict_mask)
            ttnn.synchronize_device(dev)
            used_mid = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 8
            u.backward(g_v)
            ttnn.synchronize_device(dev)
        grads = {"zb": ttnn.to_torch(zb.grad).float()}
        for k, p in params.items():
            if p.grad is not None:
                grads[k] = ttnn.to_torch(p.grad).float()
                ttnn.deallocate(p.grad)
                p.grad = None
        ttnn.deallocate(zb.grad)
        zb.grad = None
        for t in (u.value, zb_v, g_v):
            if t.is_allocated():
                ttnn.deallocate(t)
        ttnn.synchronize_device(dev)
        return grads, used_mid, stats

    try:
        g_ref, mid_ref, _ = _run(None)
        for em, min_evicted in ((7, 5), (8, 1), (9, 2), (11, 4), (15, 6)):
            _run(em)
            pre = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
            g_c, mid_c, st = _run(em)
            post = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
            assert st["evicted"] >= min_evicted
            assert mid_c < mid_ref
            assert post == pre, f"DRAM leak for evict_mask={em}: {post - pre} B/bank"
            for k in g_ref:
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        g_ref[k].flatten().unsqueeze(0), g_c[k].flatten().unsqueeze(0)
                    ).item()
                )
                assert cos >= 0.9999, f"evict_mask={em} grad {k} cosine {cos:.6f} < 0.9999"
    finally:
        if mask_v.is_allocated():
            ttnn.deallocate(mask_v)



