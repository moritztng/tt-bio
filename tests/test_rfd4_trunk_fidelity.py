"""RFD4's trunk must take its matmul fidelity through the shared `trunk_compute_kernel_config`.

It did not: `engine._build_trunk` passed the bare HiFi4 default, so `trunk_hifi3` and `trunk_hifi2`
were silently inert for RFD4 while every other trunk in tt-bio honoured them. These pin that the
wiring is there and that it is opt-in -- no lever, no change.
"""
import ast
import pathlib

import pytest

import tt_bio.tenstorrent as T

ENGINE = pathlib.Path(T.__file__).parent / "rfd4" / "engine.py"


def test_the_trunk_is_built_through_the_shared_fidelity_wrapper():
    """A grep-level pin: the lever is unreachable again the moment this call is unwrapped."""
    src = ENGINE.read_text()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "Trunk"]
    assert calls, "no Trunk(...) call in engine.py"
    for call in calls:
        first = call.args[1] if len(call.args) > 1 else None
        assert isinstance(first, ast.Call) and getattr(first.func, "id", None) == "trunk_compute_kernel_config", (
            "RFD4's Trunk must receive trunk_compute_kernel_config(compute_kernel_config()); "
            "passing the bare default makes trunk_hifi3/trunk_hifi2 inert for RFD4"
        )


def test_without_a_lever_the_fidelity_is_unchanged():
    ttnn = pytest.importorskip("ttnn")
    from tt_bio.rfd4.trunk import compute_kernel_config
    base = compute_kernel_config()
    assert base.math_fidelity == ttnn.MathFidelity.HiFi4
    wrapped = T.trunk_compute_kernel_config(base)
    assert wrapped.math_fidelity == ttnn.MathFidelity.HiFi4, "the wrapper must be a no-op with no lever set"
    for field in ("fp32_dest_acc_en", "packer_l1_acc", "math_approx_mode", "dst_full_sync_en"):
        assert getattr(wrapped, field) == getattr(base, field), f"{field} was not carried through"


def test_trunk_hifi3_is_not_in_rfd4s_graded_set():
    """It changes arithmetic, so it owes an RFD4 binder grade before it may ship on by default."""
    from tt_bio.rfd4.trunk import FAST_LEVERS, NORMAL_LEVERS
    assert "trunk_hifi3" not in NORMAL_LEVERS
    assert "trunk_hifi3" not in FAST_LEVERS
    assert "trunk_hifi2" not in NORMAL_LEVERS


@pytest.mark.parametrize("wormhole", [True, False])
def test_mask_at_mix_z8_is_wormhole_only(monkeypatch, wormhole):
    """A padded call's bfloat8_b pair stream is graded for RFD4 on Wormhole in both modes
    (336 b4, n=32 binder grade, state/rfn/WH-TAIL2.md); Blackhole runs without it."""
    from tt_bio.rfd4 import trunk as TR
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    for fast in (False, True):
        monkeypatch.setattr(T, "_FAST_MODE", fast)
        assert ("mask_at_mix_z8" in TR.mode_levers()) == wormhole
    monkeypatch.setattr(T, "_FAST_MODE", True)
    expected = TR.WH_NORMAL_LEVERS if wormhole else TR.BH_NORMAL_LEVERS
    assert TR.mode_levers() == expected


@pytest.mark.parametrize("wormhole", [True, False])
def test_pair_stream_fusions_are_wormhole_only(monkeypatch, wormhole):
    """`trimul_t1_stats`, `trimul_t1_fgmask` and `mask_at_mix_z8` stay Wormhole-only (the first two
    regressed on Blackhole), and run in both Wormhole normal and `--fast` (`WH_FAST_LEVERS == WH_NORMAL_LEVERS`).
    `trimul_t2_psig`, `trimul_t1b8_near`, `trimul_t2pk`, `trimul_ln_fused`, and the S3 token-block stack are
    promoted into both Blackhole (`BH_NORMAL_LEVERS`, `BH_FAST_LEVERS`) and Wormhole (`WH_NORMAL_LEVERS`, `WH_FAST_LEVERS`)."""
    from tt_bio.rfd4 import trunk as TR
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    monkeypatch.setattr(T, "_FAST_MODE", False)
    wh_only = {"trimul_t1_stats", "trimul_t1_fgmask", "trimul_bres_wh_dram"}
    wh_psig_near = {"trimul_t2_psig", "trimul_t1b8_near"}
    wh_both = {"trimul_t2pk", "trimul_ln_fused"}
    assert (wh_only <= TR.mode_levers()) == wormhole
    assert wh_psig_near <= TR.mode_levers()
    assert wh_both <= TR.mode_levers()
    assert ("mask_at_mix_z8" in TR.mode_levers()) == wormhole
    assert TR.WH_TOKBLOCK_LEVERS <= TR.mode_levers()
    if wormhole:
        expected = TR.NORMAL_LEVERS | {"pair_block_lofi", "pair_block_lofi_h2", "rfd4_pair_init"}
        assert (TR.mode_levers() - wh_only - wh_psig_near - wh_both - {"mask_at_mix_z8"}
                - TR.WH_TOKEN_LEVERS - TR.WH_T1_LEVERS - TR.WH_TOKBLOCK_LEVERS - TR.WH_T2_LEVERS
                - TR.WH_T1_OR_LEVERS - TR.WH_T1_LUT2Z_LEVERS - TR.WH_PWS_T1_LEVERS) == expected
        assert TR.WH_T1_LEVERS <= TR.mode_levers()
        assert TR.WH_T1_LUT2Z_LEVERS <= TR.mode_levers()
        assert TR.WH_T2_LEVERS <= TR.mode_levers()
        assert "rfd4_pair_init" in TR.mode_levers()
        assert "pair_block_lofi_h2" in TR.mode_levers()
    else:
        assert TR.mode_levers() == TR.BH_NORMAL_LEVERS
        assert TR.WH_T1_LEVERS <= TR.mode_levers()
        assert (TR.WH_T2_LEVERS & TR.mode_levers()) == {"t2_ln_nogb"}
        assert TR.BH_T2_LEVERS <= TR.mode_levers()
        assert "rfd4_pair_init" not in TR.mode_levers()
        assert "pair_block_lofi_h2" in TR.mode_levers()
    monkeypatch.setattr(T, "_FAST_MODE", True)
    assert (wh_only <= TR.mode_levers()) == wormhole
    assert TR.WH_T1_LEVERS <= TR.mode_levers()
    assert TR.WH_TOKBLOCK_LEVERS <= TR.mode_levers()
    assert wh_both <= TR.mode_levers()
    assert wh_psig_near <= TR.mode_levers()
    assert ("rfd4_pair_init" in TR.mode_levers()) == wormhole
    assert "pair_block_lofi_h2" in TR.mode_levers()
    assert TR.WH_TOKBLOCK_LEVERS <= TR.TRAIN_DROPS
    assert TR.WH_T1_LEVERS <= TR.TRAIN_DROPS
    assert TR.WH_T1_LUT2Z_LEVERS <= TR.TRAIN_DROPS
    assert "rfd4_pair_init" in TR.TRAIN_DROPS
    assert "pair_block_lofi_h2" in TR.TRAIN_DROPS
    assert not (TR.WH_TOKBLOCK_LEVERS & TR.mode_levers(training=True))
    assert not (TR.WH_T1_LEVERS & TR.mode_levers(training=True))
    assert not (TR.WH_T1_LUT2Z_LEVERS & TR.mode_levers(training=True))
    assert "rfd4_pair_init" not in TR.mode_levers(training=True)
    assert "pair_block_lofi_h2" not in TR.mode_levers(training=True)
    if wormhole:
        assert TR.mode_levers() == TR.WH_NORMAL_LEVERS == TR.WH_FAST_LEVERS
    else:
        assert TR.mode_levers() == TR.BH_FAST_LEVERS


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("wormhole", [True, False])
def test_pair_block_lofi_is_wormhole_only(monkeypatch, wormhole, fast):
    """pair_block_lofi is enabled on both Wormhole and Blackhole inference (normal and --fast) and stays off in training."""
    from tt_bio.rfd4 import trunk as TR
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    monkeypatch.setattr(T, "_FAST_MODE", fast)
    assert "pair_block_lofi" in TR.mode_levers()
    assert "pair_block_lofi" not in TR.mode_levers(training=True)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("wormhole", [True, False])
def test_token_track_levers_are_wormhole_only(monkeypatch, wormhole, fast):
    """Four of the five WH token-track levers are also promoted on Blackhole (`BH_NORMAL_LEVERS`);
    `tok_min_mm` stays Wormhole-only per D-rfn-263. None belongs in TRAIN_DROPS."""
    from tt_bio.rfd4 import trunk as TR
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    monkeypatch.setattr(T, "_FAST_MODE", fast)
    shared = TR.WH_TOKEN_LEVERS - {"tok_min_mm"}
    assert shared <= TR.mode_levers()
    assert ("tok_min_mm" in TR.mode_levers()) == wormhole
    assert not TR.WH_TOKEN_LEVERS & TR.TRAIN_DROPS


def test_bh_promote_levers_and_train_drops(monkeypatch):
    """Pin the exact 16 promoted Blackhole levers, exclusions, and training isolation."""
    from tt_bio.rfd4 import trunk as TR
    expected_16 = frozenset({
        "pair_block_lofi", "trimul_t2pk", "trimul_t2_psig", "trimul_ln_fused",
        "trimul_t1b8_near", "trimul_t1_lofi",
        "tok_exact_clean", "tok_cond_bcast", "tok_qkvg_packed", "tok_attn_mask_fused",
        "tok_rms_adaln_packed", "tok_min_mm_f16", "tok_mm2d",
        "tok_out_mm_gres", "tok_adaln_node_norm", "tok_fc_mm_gate",
    })
    assert TR.BH_PROMOTE_LEVERS == expected_16
    assert TR.BH_T1_LEVERS == frozenset({"t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4"})
    assert TR.BH_PAIR_WS_LEVERS == frozenset({"pair_block_lofi_h2"})
    assert TR.BH_BRES_DRAM_LEVERS == frozenset({"trimul_bres_bh_dram"})
    assert TR.BH_T2_LEVERS == frozenset({"t2_ln_nogb", "t2_pk_mb4", "t2_rt_alias", "t2_pk_in1"})
    assert TR.BH_T2_V2_LEVERS == frozenset({"t2_pk_all", "t2_pk_in2", "t2_z8_fpu"})
    assert TR.BH_T1_OR_LEVERS == frozenset({"trimul_t1_or"})
    assert TR.BH_T1_V3_LEVERS == frozenset({"trimul_t1_v3"})
    assert TR.BH_TOK_W8_LEVERS == frozenset({
        "tok_mmgate_lofi_b8", "tok_mmgres_bh_opt", "tok_qkvg_bh_opt", "tok_adaln_b8",
    })
    assert (
        TR.BH_NORMAL_LEVERS
        == TR.NORMAL_LEVERS
        | expected_16
        | TR.BH_T1_LEVERS
        | TR.BH_PAIR_WS_LEVERS
        | TR.BH_T2_LEVERS
        | TR.BH_T2_V2_LEVERS
        | TR.BH_T1_OR_LEVERS
        | TR.BH_T1_V3_LEVERS
        | TR.BH_BRES_DRAM_LEVERS
        | TR.BH_TOK_W8_LEVERS
    )
    assert TR.BH_FAST_LEVERS == TR.BH_NORMAL_LEVERS
    assert not (TR.BH_PROMOTE_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_T1_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_PAIR_WS_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_BRES_DRAM_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_BRES_DRAM_LEVERS & TR.WH_NORMAL_LEVERS)
    assert not (TR.BH_BRES_DRAM_LEVERS & TR.WH_FAST_LEVERS)
    assert not (TR.BH_T2_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_T2_V2_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_T2_V2_LEVERS & TR.WH_NORMAL_LEVERS)
    assert not (TR.BH_T2_V2_LEVERS & TR.WH_FAST_LEVERS)
    assert not (TR.BH_T1_OR_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_T1_V3_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_T1_V3_LEVERS & TR.FAST_LEVERS)
    assert not (TR.BH_T1_V3_LEVERS & TR.WH_NORMAL_LEVERS)
    assert not (TR.BH_T1_V3_LEVERS & TR.WH_FAST_LEVERS)
    assert not (TR.BH_TOK_W8_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.BH_TOK_W8_LEVERS & TR.WH_NORMAL_LEVERS)
    assert not (TR.BH_TOK_W8_LEVERS & TR.WH_FAST_LEVERS)
    assert TR.WH_T1_OR_LEVERS == frozenset({"trimul_t1_or"})
    assert TR.WH_T1_OR_LEVERS <= TR.WH_NORMAL_LEVERS
    assert TR.WH_T1_OR_LEVERS <= TR.WH_FAST_LEVERS
    assert TR.WH_T1_OR_LEVERS <= TR.TRAIN_DROPS
    assert TR.WH_T1_LUT2Z_LEVERS == frozenset({"t1_lut2z_ns"})
    assert TR.WH_T1_LUT2Z_LEVERS <= TR.WH_NORMAL_LEVERS
    assert TR.WH_T1_LUT2Z_LEVERS <= TR.WH_FAST_LEVERS
    assert TR.WH_T1_LUT2Z_LEVERS <= TR.TRAIN_DROPS
    assert not (TR.WH_T1_LUT2Z_LEVERS & TR.BH_NORMAL_LEVERS)
    assert not (TR.WH_T1_LUT2Z_LEVERS & TR.BH_FAST_LEVERS)
    assert not (TR.WH_T1_LUT2Z_LEVERS & TR.NORMAL_LEVERS)
    assert not (TR.WH_T1_LUT2Z_LEVERS & TR.FAST_LEVERS)
    assert TR.BH_PAIR_WS_LEVERS <= TR.WH_NORMAL_LEVERS
    assert TR.BH_PAIR_WS_LEVERS <= TR.WH_FAST_LEVERS
    assert not ({"tok_min_mm", "trimul_t1_stats", "trimul_t1_fgmask", "mask_at_mix_z8", "t2_retile_batch", "t2_lofi"} & TR.BH_NORMAL_LEVERS)
    assert TR.BH_T1_LEVERS <= TR.TRAIN_DROPS
    assert TR.BH_PAIR_WS_LEVERS <= TR.TRAIN_DROPS
    assert TR.BH_BRES_DRAM_LEVERS <= TR.TRAIN_DROPS
    assert TR.BH_T2_LEVERS <= TR.TRAIN_DROPS
    assert TR.BH_T2_V2_LEVERS <= TR.TRAIN_DROPS
    assert TR.BH_T1_OR_LEVERS <= TR.TRAIN_DROPS
    assert TR.BH_T1_V3_LEVERS <= TR.TRAIN_DROPS
    assert TR.BH_TOK_W8_LEVERS <= TR.TRAIN_DROPS
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    for fast in (False, True):
        monkeypatch.setattr(T, "_FAST_MODE", fast)
        assert TR.mode_levers(training=False) == TR.BH_NORMAL_LEVERS
        assert not (
            (
                (
                    expected_16
                    | TR.BH_T1_LEVERS
                    | TR.BH_PAIR_WS_LEVERS
                    | TR.BH_T2_LEVERS
                    | TR.BH_T2_V2_LEVERS
                    | TR.BH_T1_OR_LEVERS
                    | TR.BH_BRES_DRAM_LEVERS
                    | TR.BH_TOK_W8_LEVERS
                )
                - TR.WH_TOKEN_LEVERS
            )
            & TR.mode_levers(training=True)
        )
    # Non-S3 BH-only levers stay off Wormhole; S3 tokblock levers are promoted on both arches.
    assert not ({"tok_rms_adaln_packed", "tok_min_mm_f16", "tok_mm2d"} & TR.WH_NORMAL_LEVERS)
    assert TR.WH_TOKBLOCK_LEVERS <= TR.WH_NORMAL_LEVERS
    assert TR.WH_TOKBLOCK_LEVERS <= TR.WH_FAST_LEVERS
    assert TR.WH_T2_LEVERS == frozenset({"t2_ln_nogb", "t2_retile_batch", "t2_sbw4", "t2_sig_lut2", "t2_wh_h3_m4"})
    assert TR.WH_T2_LEVERS <= TR.WH_NORMAL_LEVERS
    assert TR.WH_T2_LEVERS <= TR.WH_FAST_LEVERS
    assert TR.WH_T2_LEVERS <= TR.TRAIN_DROPS
    assert (TR.WH_T2_LEVERS & TR.BH_NORMAL_LEVERS) == {"t2_ln_nogb"}
    assert not (TR.WH_T2_LEVERS & TR.NORMAL_LEVERS)
    assert "t2_lofi" not in TR.WH_NORMAL_LEVERS
    assert "t2_lofi" not in TR.WH_FAST_LEVERS
    assert TR.WH_FAST_LEVERS == TR.WH_NORMAL_LEVERS


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("wormhole", [True, False])
def test_pair_recycle_is_in_every_set(monkeypatch, wormhole, fast):
    """The one-program recycle is graded on both archs, normal and --fast (state/rfn/GRADE2.md 7, 11, 15)."""
    from tt_bio.rfd4 import trunk as TR
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    monkeypatch.setattr(T, "_FAST_MODE", fast)
    assert "pair_recycle" in TR.mode_levers()


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("wormhole", [True, False])
def test_pair_bias_fuse_is_in_every_set(monkeypatch, wormhole, fast):
    """Fused pair bias is graded on both archs, normal and --fast (`WH_FAST_LEVERS == WH_NORMAL_LEVERS`)."""
    from tt_bio.rfd4 import trunk as TR
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    monkeypatch.setattr(T, "_FAST_MODE", fast)
    assert "pair_bias_fuse" in TR.mode_levers()
