"""Card-free unit tests for rfn-wh-t2 levers (`t2_ln_nogb`, `t2_lofi`, `t2_retile_batch`)."""
import pathlib

import pytest
import torch

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROMOTED_WH = ("t2_ln_nogb", "t2_retile_batch", "t2_sbw4", "t2_sig_lut2", "t2_wh_h3_m4")
OPT_IN_ONLY = ("t2_lofi",)
NEW_LEVERS = PROMOTED_WH + OPT_IN_ONLY


def test_wh_t2_levers_isolation_and_promotion():
    assert R.WH_T2_LEVERS == frozenset(PROMOTED_WH)
    for name in NEW_LEVERS:
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name in R.TRAIN_DROPS
        assert name not in T.NORMAL_LEVERS
        assert name not in T.FAST_LEVERS
        assert name not in R.NORMAL_LEVERS
        assert name not in R.FAST_LEVERS
    for name in ("t2_retile_batch", "t2_sbw4", "t2_sig_lut2", "t2_wh_h3_m4", "t2_lofi"):
        assert name not in R.BH_NORMAL_LEVERS
        assert name not in R.BH_FAST_LEVERS
    assert "t2_ln_nogb" in R.BH_NORMAL_LEVERS
    assert "t2_ln_nogb" in R.BH_FAST_LEVERS
    for name in PROMOTED_WH:
        assert name in R.WH_NORMAL_LEVERS
        assert name in R.WH_FAST_LEVERS
    for name in OPT_IN_ONLY:
        assert name not in R.WH_NORMAL_LEVERS
        assert name not in R.WH_FAST_LEVERS


def test_t2_wh_z8_lever_guards_bf16_z_on_wormhole(monkeypatch):
    ttnn = pytest.importorskip("ttnn")

    class _Dummy:
        def __init__(self, dtype):
            self.dtype = dtype

    z_bfp8 = _Dummy(ttnn.bfloat8_b)
    z_bf16 = _Dummy(ttnn.bfloat16)

    monkeypatch.setattr(TT, "T2_LN_NO_GB", 0)
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    for name in PROMOTED_WH:
        with T.lever_scope(frozenset({name})):
            assert TT._t2_wh_z8_lever(name, z_bfp8) is True
            assert TT._t2_wh_z8_lever(name, z_bf16) is False
        with T.lever_scope(frozenset()):
            assert TT._t2_wh_z8_lever(name, z_bfp8) is False
            assert TT._t2_wh_z8_lever(name, z_bf16) is False
    with T.lever_scope(frozenset({"t2_ln_nogb"})):
        assert TT.t2_nogb_enabled(z_bfp8) is True
        assert TT.t2_nogb_enabled(z_bf16) is False

    # Blackhole is unaffected by the Wormhole bf16-z guard.
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    for name in PROMOTED_WH:
        with T.lever_scope(frozenset({name})):
            assert TT._t2_wh_z8_lever(name, z_bfp8) is True
            assert TT._t2_wh_z8_lever(name, z_bf16) is True

    # Explicit bench knobs bypass the guard.
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.lever_scope(frozenset()):
        assert TT._t2_wh_z8_lever("t2_retile_batch", z_bf16, forced=1) is True
    monkeypatch.setattr(TT, "T2_LN_NO_GB", 1)
    with T.lever_scope(frozenset()):
        assert TT.t2_nogb_enabled(z_bf16) is True


def test_t2_host_weights_fold_gamma_exact_fp64():
    gen = torch.Generator().manual_seed(7)
    K, N = 256, 384
    wp = torch.randn(K, N, generator=gen, dtype=torch.bfloat16)
    gamma = (1.1 + 0.5 * torch.randn(K, generator=gen)).to(torch.bfloat16)
    xn = torch.randn(2, 16, K, generator=gen, dtype=torch.bfloat16)

    wf = TT.t2_host_weights(wp, gamma)
    assert tuple(wf.shape) == (K, N)
    assert wf.dtype == torch.float32

    ref = (xn.double() * gamma.double().view(1, 1, K)) @ wp.double()
    got = xn.double() @ wf.double()
    rel = float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
    assert rel < 1e-6


def test_t2_lofi_wh_opt_in_does_not_weaken_lofi_allowed(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(TT, "T2_LOFI", False)
    monkeypatch.setattr(TT, "T2_LOFI_WH", False)
    monkeypatch.setattr(TT, "T2_HIFI2", False)
    assert T.lofi_allowed() is False
    with T.lever_scope(frozenset({"trimul_t2_lofi"})):
        assert TT.t2_mm_fid(8, 12, False) is None
    with T.lever_scope(frozenset({"t2_lofi"})):
        assert TT.t2_mm_fid(8, 12, False) == ttnn.MathFidelity.LoFi
        assert TT.t2_mm_fid(8, 12, True) is None
    monkeypatch.setattr(TT, "T2_LOFI_WH", True)
    with T.lever_scope(frozenset()):
        assert TT.t2_mm_fid(8, 12, False) == ttnn.MathFidelity.LoFi
        assert TT.t2_mm_fid(8, 12, True) is None


def test_t2pk_cb_bytes_nogb_and_t2stats_compat():
    ttnn = pytest.importorskip("ttnn")
    base = TT._t2pk_cb_bytes(
        kt=8, nt=12, Mb=2, xdt=ttnn.bfloat8_b, gdt=ttnn.bfloat8_b, zdt=ttnn.bfloat16,
        psig=2, ln_batch=True, stats=False, pk_in=2,
    )
    nogb_no_fuse = TT._t2pk_cb_bytes(
        kt=8, nt=12, Mb=2, xdt=ttnn.bfloat8_b, gdt=ttnn.bfloat8_b, zdt=ttnn.bfloat16,
        psig=2, ln_batch=True, stats=False, pk_in=2, no_gb=True, ln_fused=0,
    )
    nogb_fused1 = TT._t2pk_cb_bytes(
        kt=8, nt=12, Mb=2, xdt=ttnn.bfloat8_b, gdt=ttnn.bfloat8_b, zdt=ttnn.bfloat16,
        psig=2, ln_batch=True, stats=False, pk_in=2, no_gb=True, ln_fused=1,
    )
    assert base - nogb_no_fuse == 2 * 8 * 2048            # c_8 + c_9 dropped (32,768 B)
    assert nogb_no_fuse - nogb_fused1 == (16 - 2) * 4096  # c_17 shrunk Mb*kt -> Mb (57,344 B)
    assert base - nogb_fused1 == 90_112
    assert nogb_fused1 <= int(0.85 * 1_499_136)

    # T2STATS compatibility: stats=True keeps c_17 at max(kt, nt) while still dropping c_8/c_9.
    st_base = TT._t2pk_cb_bytes(
        kt=8, nt=12, Mb=2, xdt=ttnn.bfloat8_b, gdt=ttnn.bfloat8_b, zdt=ttnn.bfloat16,
        psig=2, ln_batch=False, stats=True, pk_in=2,
    )
    st_nogb = TT._t2pk_cb_bytes(
        kt=8, nt=12, Mb=2, xdt=ttnn.bfloat8_b, gdt=ttnn.bfloat8_b, zdt=ttnn.bfloat16,
        psig=2, ln_batch=False, stats=True, pk_in=2, no_gb=True, ln_fused=1,
    )
    assert st_base - st_nogb == 2 * 8 * 2048

    # Non-retile _t2_tiles drops 2*kt bf16 tiles under no_gb.
    assert TT._t2_tiles(8, 12, 2) - TT._t2_tiles(8, 12, 2, no_gb=True) == 16


def test_compute_and_reader_kernel_invariants():
    compute = (ROOT / "tt_bio/kernels/trimul_tail_res/compute_ln.cpp").read_text()
    reader = (ROOT / "tt_bio/kernels/trimul_tail_res/reader_ln.cpp").read_text()

    # T2_PSIG packer SFPU re-init stays right after retile_unit.
    idx_retile = compute.index("ALWI void retile_unit(uint32_t row0 = 0, uint32_t nrows = 32)")
    idx_end = compute.index("ALWI void layer_norm_row()")
    assert "llk_math_eltwise_unary_sfpu_silu_init<true>()" in compute[idx_retile:idx_end]
    assert "T2_RETILE_BATCH" in compute[idx_retile:idx_end]
    assert "llk_unpack_tilize(cb_rm, (row0 + i0 + k) * 32, 1)" in compute[idx_retile:idx_end]
    assert "tilize_block(cb_rm, 32" not in compute[idx_retile:idx_end]

    # T2_LN_NO_GB defines LN_NO_GB before ln_prologue.hpp and preserves gm_args/bt_args/wg_args slots.
    assert compute.index("#define LN_NO_GB 1") < compute.index('#include "../common/ln_prologue.hpp"')
    assert reader.index("gm_args") < reader.index("bt_args") < reader.index("wg_args")
    assert "noc_async_read_barrier();" in reader
    assert "#if !T2_LN_NO_GB" in reader
    assert "weight_mcast::send<7>(addr, bytes, 1);" in reader


def test_t2_sig_lut2_wh_promoted_t2_only_and_amod_guard(monkeypatch):
    assert "t2_sig_lut2" in T.LEVERS
    assert "t2_sig_lut2" in T.UNGRADED_LEVERS
    assert "t2_sig_lut2" in R.TRAIN_DROPS
    for s in (T.NORMAL_LEVERS, T.FAST_LEVERS, R.NORMAL_LEVERS, R.FAST_LEVERS,
              R.BH_NORMAL_LEVERS, R.BH_FAST_LEVERS):
        assert "t2_sig_lut2" not in s
    for s in (R.WH_T2_LEVERS, R.WH_NORMAL_LEVERS, R.WH_FAST_LEVERS):
        assert "t2_sig_lut2" in s

    monkeypatch.setattr(TT, "SIGPOLY_OV", None)
    monkeypatch.setattr(TT, "SIGPOLY", True)
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.lever_scope(frozenset({"trimul_sig6", "trimul_sig_lut2"})):
        assert TT._sigpoly(True, t2=False) == 2
        assert TT._sigpoly(True, t2=True) == 2
    with T.lever_scope(frozenset({"trimul_sig6", "t2_sig_lut2"})):
        assert TT._sigpoly(True, t2=False) == 2
        assert TT._sigpoly(False, t2=True) == 2
        assert TT._sigpoly(True, t2=True) == 3

        ttnn = pytest.importorskip("ttnn")

        class _Dummy:
            def __init__(self, dtype):
                self.dtype = dtype

        assert TT._sigpoly(True, t2=True, resid=_Dummy(ttnn.bfloat8_b)) == 3
        assert TT._sigpoly(True, t2=True, resid=_Dummy(ttnn.bfloat8_b), retile=True) == 3
        assert TT._sigpoly(True, t2=True, resid=_Dummy(ttnn.bfloat8_b), retile=False) == 2
        assert TT._sigpoly(True, t2=True, resid=_Dummy(ttnn.bfloat16)) == 2
        monkeypatch.setattr(T, "is_wormhole", lambda: False)
        assert TT._sigpoly(True, t2=True, resid=_Dummy(ttnn.bfloat16)) == 2

    lut2 = (ROOT / "tt_bio/kernels/trimul_gin_moved/sigmoid_lut2.hpp").read_text()
    assert "SIG_LUT2_AMOD = ADDR_MOD_3" in lut2
    assert "math::set_addr_mod_base()" in lut2
    assert "math::clear_addr_mod_base()" in lut2
    assert "ADDR_MOD_7," not in lut2


def test_t2_wh_h3_m4_scope_and_cb_budget(monkeypatch):
    ttnn = pytest.importorskip("ttnn")

    class _Dummy:
        def __init__(self, dtype):
            self.dtype = dtype

    z_bfp8 = _Dummy(ttnn.bfloat8_b)
    z_bf16 = _Dummy(ttnn.bfloat16)

    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(T, "hifi2_allowed", lambda: False)
    monkeypatch.setattr(T, "lofi_allowed", lambda: False)
    monkeypatch.setattr(TT, "T2_LOFI_WH", False)
    monkeypatch.setattr(TT, "T2_LOFI", False)
    monkeypatch.setattr(TT, "T2_HIFI2", False)

    with T.lever_scope(frozenset({"t2_wh_h3_m4"})):
        assert TT._t2_wh_h3_m4_ok(resid=z_bfp8, retile=object()) is True
        assert TT._t2_wh_h3_m4_ok(resid=z_bfp8, retile=None) is False
        assert TT._t2_wh_h3_m4_ok(resid=z_bf16, retile=object()) is False
        assert TT.t2_mm_fid(8, 12, False, resid=z_bfp8, retile=object()) == ttnn.MathFidelity.HiFi3
        assert TT.t2_mm_fid(8, 12, False, resid=z_bfp8, retile=None) is None
        assert TT.t2_mm_fid(8, 12, False, resid=z_bf16, retile=object()) is None
        # xpace=8 measured on WH .110 chip 28 (p27_t2pk, 352 b8 T2PK, 1000 MHz): xp8_g4_w4 7.1187 ms/call
        # vs xp0_g4_w4 7.5463 ms/call, bit-identical (eq=True, maxd=0.0). Credit pacing only.
        assert TT._t2_pace(8, 12, z_bfp8, z_bfp8, None, psig=2, retile=object(), resid=z_bfp8) == (8, 4, 4)
        assert TT._t2_pace(8, 12, z_bfp8, z_bfp8, None, psig=2, retile=None, resid=z_bfp8) == (0, 0, 0)

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.lever_scope(frozenset({"t2_wh_h3_m4"})):
        assert TT._t2_wh_h3_m4_ok(resid=z_bfp8, retile=object()) is False
        assert TT.t2_mm_fid(8, 12, False, resid=z_bfp8, retile=object()) is None

    # Exact WH L1 CB budget for kt=8, nt=12, Mb=4, pk_in=2, bfp8 x/g/z, no_gb + rt_alias + drop_var + mr_alias + xc_p_alias.
    cb_b = TT._t2pk_cb_bytes(8, 12, 4, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b,
                             psig=2, ln_batch=True, stats=False, pk_in=2, no_gb=True,
                             ln_fused=1, rt_alias=True, drop_var=True, mr_alias=True, xc_p_alias=True)
    assert cb_b == 1_159_168
    assert cb_b <= 1_186_110


def test_t2pk_would_serve_single_def_and_wh_h3_m4(monkeypatch):
    import ast
    import inspect

    src = (ROOT / "tt_bio/trimul_tail.py").read_text()
    tree = ast.parse(src)
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "t2pk_would_serve"]
    assert len(defs) == 1, f"expected 1 t2pk_would_serve def, found {len(defs)}"

    sig = inspect.signature(TT.t2pk_would_serve)
    assert "wdt" in sig.parameters
    assert "check_free_l1" in sig.parameters

    ttnn = pytest.importorskip("ttnn")

    class _Dummy:
        def __init__(self, dtype, mem_cfg):
            self.dtype = dtype
            self._mem_cfg = mem_cfg

        def memory_config(self):
            return self._mem_cfg

    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1_461_248)
    monkeypatch.setattr(T, "get_device", lambda: object())
    monkeypatch.setattr(TT, "_t2_free_l1", lambda dev: 1_461_248)

    g = _Dummy(ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG)
    resid = _Dummy(ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG)
    with T.lever_scope(frozenset({"trimul_t2pk", "t2_wh_h3_m4", "t2_ln_nogb"})):
        monkeypatch.setattr(TT, "T2PK_MIN_BAL", 0.85)
        assert TT.t2pk_would_serve(1, 352, 8, 12, (8, 9), ttnn.bfloat8_b, g, resid,
                                   no_gb=True, check_free_l1=True, wdt=ttnn.bfloat8_b) is False
        monkeypatch.setattr(TT, "T2PK_MIN_BAL", 0.84)
        assert TT.t2pk_would_serve(1, 352, 8, 12, (8, 9), ttnn.bfloat8_b, g, resid,
                                   no_gb=True, check_free_l1=True, wdt=ttnn.bfloat8_b) is True
        # Ensure _t2_free_l1 is honored (tight free L1 rejects without raising).
        monkeypatch.setattr(TT, "_t2_free_l1", lambda dev: 100_000)
        assert TT.t2pk_would_serve(1, 352, 8, 12, (8, 9), ttnn.bfloat8_b, g, resid,
                                   no_gb=True, check_free_l1=True, wdt=ttnn.bfloat8_b) is False

