"""Protenix's precision levers: one named switch each, a mode is a set of names, and a model's set
is active only inside its own build and fold. Host only: no device is opened."""
from __future__ import annotations

import pytest

import tt_bio.tenstorrent as T


def test_fast_set_never_holds_the_grid_dependent_lever_or_an_ungraded_one():
    assert T.FAST_LEVERS <= frozenset(T.LEVERS) and "triatt_b8" not in T.FAST_LEVERS
    assert not T.UNGRADED_LEVERS & (T.FAST_LEVERS | T.NORMAL_LEVERS)
    assert T.NORMAL_LEVERS <= T.FAST_LEVERS
    # graded and ceiling-tested for Boltz-2 on Wormhole only: a model takes it by naming it, never through the shared set
    assert "pwa_heads" not in T.FAST_LEVERS


def test_a_model_names_its_own_sets_and_the_harness_switch_still_wins(monkeypatch):
    from tt_bio import openfold3_fold as of3
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "_FAST_MODE", True)
    assert T.model_levers() == T.FAST_LEVERS
    assert T.model_levers(of3.NORMAL_LEVERS, of3.FAST_LEVERS) == of3.FAST_LEVERS == of3.NORMAL_LEVERS | {
        "dit_s16", "diffusion_bf16", "trimul_t1", "trimul_t2", "trimul_t2cm", "transition_ws", "dit_fuse", "edm_device",
        "ws_l1dest", "dit_kc", "dit_mask16", "triatt_ln", "dit_b8", "ws_lofi", "dit_l1",
        "apb_ln", "trimul_sig6", "trimul_bres", "trimul_bres_hifi2", "triatt_hifi2",
        "dit_sigf32", "triatt_ln_b8", "triatt_ln_b8g", "ws_psilu", "dit_mask8"}
    monkeypatch.setenv("TT_BIO_LEVERS", "fast")
    assert T.model_levers(of3.NORMAL_LEVERS, of3.FAST_LEVERS) == T.FAST_LEVERS
    monkeypatch.setattr(T, "_FAST_MODE", False)
    monkeypatch.delenv("TT_BIO_LEVERS")
    assert T.model_levers(of3.NORMAL_LEVERS, of3.FAST_LEVERS) == of3.NORMAL_LEVERS
    assert of3.NORMAL_LEVERS == T.NORMAL_LEVERS - {"transition_bw", "transition_shard"} | {"opm_jd", "dit_qsplit", "trimul_t1", "trimul_t2", "trimul_t2cm", "transition_ws", "ws_l1dest", "triatt_ln", "edm_device", "atom_l1"}
    assert of3.FAST_LEVERS - of3.WH_FAST_LEVERS == {"ws_lofi", "trimul_t2cm", "trimul_bres_hifi2"}   # LoFi/HiFi2-bres BH-only; plain T2 faster on WH
    assert of3.WH_FAST_LEVERS <= set(T.LEVERS) and of3.WH_FAST_LEVERS - of3.FAST_LEVERS == {
        "trimul_t1_psig", "trimul_t2_psig", "trimul_t2fold", "triatt_tail_t_pipe", "dit_kv_res", "dit_kl1",
        "conf_dev_s", "triatt_k1", "ref_memo",
        "triatt_sdpa_tail", "triatt_sdpa_f32s", "triatt_tail_bias", "triatt_head_groups",
        "trimul_skip_ones_mask", "trimul_x8", "pair_x8t", "adaln_mod", "trimul_t1b8", "ws_ln", "ws_ln_t1l1",
        "pair_trans_pb"}
    assert of3.NORMAL_LEVERS <= of3.FAST_LEVERS
    _wh_n_only = {"dit_qbox", "dit_q128", "dit_sdpa_rd", "dit_mask_chain", "dit_mask_mcast"}
    assert of3.WH_NORMAL_LEVERS - of3.WH_FAST_LEVERS == _wh_n_only   # bit-exact in normal (-2.33%/-3.20%), slower in WH --fast
    assert of3.WH_NORMAL_LEVERS ^ of3.NORMAL_LEVERS == {
        "trimul_bres", "trimul_t2cm", "conf_dev_s", "ref_memo",
        "triatt_sdpa_tail", "triatt_sdpa_f32s", "trimul_x8", "pair_x8t",
        "triatt_tail_bias", "triatt_head_groups", "trimul_skip_ones_mask",
        "dit_qbox", "dit_q128", "dit_sdpa_rd", "dit_mask_chain", "dit_mask_mcast",
        "triatt_tail_t_pipe", "ws_psilu"}
    # OpenFold3 adds the bf16 fused DiT in normal mode; OpenBind-0 failed its grade and keeps the fp32 DiT, fused on Wormhole.
    assert of3.NORMAL_MODEL_LEVERS["openfold3"] == {"dit_s16", "diffusion_bf16", "dit_fuse", "dit_l1"}
    assert of3.WH_NORMAL_MODEL_LEVERS["openfold3"] == of3.NORMAL_MODEL_LEVERS["openfold3"] | {"dit_kc", "dit_mask16"}
    assert set(of3.NORMAL_MODEL_LEVERS) == {"openfold3"} and set(of3.WH_NORMAL_MODEL_LEVERS) == {"openfold3", "openbind"}
    assert of3.WH_NORMAL_MODEL_LEVERS["openbind"] == (
        {"dit_fuse", "dit_l1", "dit_kl1", "apb_ln", "trimul_sig6"}
        | of3._OB_WH_NORMAL_PLN_PB
        | of3._OB_WH_NORMAL_WSE_IL4_FC)
    assert of3.NORMAL_LEVERS | of3.NORMAL_MODEL_LEVERS["openfold3"] <= of3.FAST_LEVERS
    assert all((of3.WH_NORMAL_LEVERS - _wh_n_only) | (v - of3._OB_WH_NORMAL_PLN_PB - of3._OB_WH_NORMAL_WSE_IL4_FC) <= of3.WH_FAST_LEVERS for v in of3.WH_NORMAL_MODEL_LEVERS.values())
    bh_normal, bh_fast = of3.BH_MODEL_LEVERS["openfold3"]
    assert set(of3.BH_MODEL_LEVERS) == {"openfold3", "openbind"} and (bh_normal | bh_fast) <= set(T.LEVERS)
    assert bh_fast - of3.FAST_LEVERS == of3._OF3_BH_TRUNK | {"ws_lut2", "dit_hifi2"} | ((of3._OF3_BH_FAST_2X | of3._OF3_BH_FAST_25X | of3._OF3_BH_FAST_3X | of3._OF3_BH_FAST_OPM_FC | of3._OF3_BH_FAST_SINGLE_MANY) - of3.FAST_LEVERS)
    assert of3.FAST_LEVERS - bh_fast == {"trimul_t2cm"} and "trimul_t2cm" not in bh_normal
    assert bh_normal - bh_fast == set()
    assert not ({"opm_prologue", "opm_fused", "opm_b8cfg"} & bh_fast)
    assert "opm_fused_chunked" in bh_normal and "opm_fused_chunked" in bh_fast
    assert of3._OF3_BH_NORMAL_DITOPT <= bh_normal
    assert "dit_lofi" in bh_fast and "dit_lofi" not in bh_normal
    bh_ob_normal, bh_ob_fast = of3.BH_MODEL_LEVERS["openbind"]
    assert (bh_ob_normal | bh_ob_fast) <= set(T.LEVERS)
    assert bh_ob_normal == (of3.NORMAL_LEVERS - {"trimul_t2cm"}) | of3._OB_BH_NORMAL_PLNPB_EXNOS_FC | of3._OB_BH_NORMAL_WHNORM | of3._OB_BH_NORMAL_BHTRK | of3._OB_BH_NORMAL_DITOPT
    assert "trimul_t2cm" not in bh_ob_normal and of3._OB_BH_NORMAL_DITOPT <= bh_ob_normal
    # The B=1 cross-fold step is Blackhole --fast on both; openbind graded it with that step's own EDM knobs on top.
    assert bh_ob_fast == (bh_fast - of3._OF3_BH_FAST_3X) | of3._OB_BH_FAST_SINGLE_MANY
    assert of3._OF3_BH_FAST_SINGLE_MANY <= bh_fast and of3._OB_BH_FAST_SINGLE_MANY <= bh_ob_fast
    assert not ((of3._OB_BH_FAST_SINGLE_MANY - of3._OF3_BH_FAST_SINGLE_MANY) & (bh_fast | bh_normal | bh_ob_normal))
    assert not (of3._OF3_BH_FAST_3X & bh_ob_fast)
    assert "opm_fused_chunked" in bh_ob_normal and "opm_fused_chunked" in bh_ob_fast
    assert len(of3._OF3_BH_NORMAL_SK_KNOBS) == 14
    wh_normal, wh_fast = of3.WH_MODEL_LEVERS["openfold3"]
    assert set(of3.WH_MODEL_LEVERS) == {"openfold3", "openbind"} and (wh_normal | wh_fast) <= set(T.LEVERS)
    assert wh_fast - of3.WH_FAST_LEVERS == of3._OF3_WH_FAST_DIT64 | of3._OF3_WH_FAST_W2 | of3._OF3_WH_FAST_B2O_LEVERS | of3._OF3_WH_FAST_OPM_FC
    assert wh_normal == of3.WH_NORMAL_LEVERS | of3.WH_NORMAL_MODEL_LEVERS["openfold3"]
    ob_normal, ob_fast = of3.WH_MODEL_LEVERS["openbind"]
    assert (ob_normal | ob_fast) <= set(T.LEVERS)
    assert ob_fast - of3.WH_FAST_LEVERS == of3._OF3_WH_FAST_DIT64 | of3._OF3_WH_FAST_W2 | of3._OF3_WH_FAST_B2O_LEVERS | of3._OF3_WH_FAST_OPM_FC
    assert ob_normal == of3.WH_NORMAL_LEVERS | of3.WH_NORMAL_MODEL_LEVERS["openbind"]


def test_parse_expands_modes_and_rejects_unknown_names():
    assert T.parse_levers("fast") == T.FAST_LEVERS
    assert T.parse_levers("normal,opm_b8") == T.NORMAL_LEVERS | {"opm_b8"}
    assert T.parse_levers("") == T.parse_levers("none") == frozenset()
    with pytest.raises(ValueError, match="unknown precision lever"):
        T.parse_levers("lofi,bfp2")


def test_parse_adds_and_drops_after_the_first_term():
    assert T.parse_levers("fast-lofi-acc_off") == T.FAST_LEVERS - {"lofi", "acc_off"}
    assert T.parse_levers("normal+opm_b8+lofi") == T.NORMAL_LEVERS | {"opm_b8", "lofi"}
    assert T.parse_levers("fast+triatt_b8") == T.FAST_LEVERS | {"triatt_b8"}


def test_levers_restore_the_previous_set_even_on_error():
    assert not T.lever("lofi")
    with pytest.raises(RuntimeError):
        with T.levers("lofi,opm_b8"):
            assert T.lever("lofi") and T.lever("opm_b8") and not T.lever("acc_off")
            with T.levers(()):
                assert not T.lever("lofi")
            assert T.lever("lofi")
            raise RuntimeError
    assert T._LEVERS == frozenset()


def test_triatt_formats_follow_the_levers():
    with T.levers("triatt_bias_b8"):
        assert T._triatt_bias_b8() and not T._triatt_b8()
    assert not T._triatt_bias_b8()


def test_dit_lowp_formats_follow_the_dit_dtype_and_the_levers():
    ttnn, ckc = T.ttnn, object()
    with T.levers("dit_mm16+dit_b8"):
        mm16, b8 = T.dit_lowp(ttnn.float32, ckc), T.dit_lowp(ttnn.bfloat16, ckc)
    assert (mm16.w, mm16.act, mm16.out, mm16.k1, mm16.ckc) == (ttnn.bfloat16, ttnn.bfloat16, ttnn.float32, True, ckc)
    assert (b8.w, b8.act, b8.mid, b8.out, b8.k1) == (ttnn.bfloat8_b,) * 3 + (ttnn.bfloat16, False)
    assert not b8.ckc.fp32_dest_acc_en
    with T.levers("dit_b8"):
        f32 = T.dit_lowp(ttnn.float32, ckc)
    assert (f32.w, f32.act, f32.mid, f32.out, f32.k1, f32.qkv) == (ttnn.bfloat8_b,) * 3 + (ttnn.float32, True, ttnn.float32)
    assert f32.ckc.fp32_dest_acc_en
    assert (mm16.qkv, b8.qkv) == (ttnn.float32, ttnn.bfloat16)
    with T.levers("dit_mm16+dit_qkv16"):
        assert T.dit_lowp(ttnn.float32, ckc).qkv == ttnn.bfloat16
    with T.levers("dit_mm16"):
        assert T.dit_lowp(ttnn.bfloat16, ckc) is None
    assert T.dit_lowp(ttnn.float32, ckc) is None


def test_dit_hifi2_drops_the_fp32_dits_bf16_linears_to_hifi2_and_keeps_fp32_accumulation(monkeypatch):
    ttnn = T.ttnn
    monkeypatch.setattr(T, "hifi2_allowed", lambda: True)
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                           fp32_dest_acc_en=True, packer_l1_acc=True)
    with T.levers("dit_mm16+dit_hifi2"):
        h2 = T.dit_lowp(ttnn.float32, ckc).ckc
    with T.levers("dit_mm16"):
        assert T.dit_lowp(ttnn.float32, ckc).ckc is ckc
    assert (h2.math_fidelity, h2.fp32_dest_acc_en, h2.packer_l1_acc) == (ttnn.MathFidelity.HiFi2, True, True)
    assert ckc.math_fidelity == ttnn.MathFidelity.HiFi4


@pytest.mark.parametrize("fast", [False, True])
def test_checkpoint_entry_takes_the_modes_set(monkeypatch, tmp_path, fast):
    import torch
    import tt_bio.protenix as P

    want = P.FAST_LEVERS if fast else P.NORMAL_LEVERS
    seen = {}

    def fake_init(self, sd, ckc, dev, **kw):
        seen.update(kw)

    monkeypatch.setattr(P.Protenix, "__init__", fake_init)
    monkeypatch.setattr(T, "_FAST_MODE", fast)
    monkeypatch.setattr(T, "is_wormhole", lambda: False)  # the Wormhole sets have their own tests
    ckpt = tmp_path / "w.pt"
    torch.save({"model": {}}, ckpt)
    P.Protenix.load_from_checkpoint(str(ckpt), compute_kernel_config=object(), device=object())
    assert seen["levers"] == want
    monkeypatch.setenv("TT_BIO_LEVERS", "fast-lofi")
    P.Protenix.load_from_checkpoint(str(ckpt), compute_kernel_config=object(), device=object())
    assert T.parse_levers(seen["levers"]) == T.FAST_LEVERS - {"lofi"}


def test_fold_runs_under_the_models_levers_and_restores():
    import tt_bio.boltz2 as B

    for wrap in (T.under_levers, T.under_lever_scope, B._under_levers):
        class M:
            _levers = frozenset({"acc_off"})
            use_tenstorrent = True

            @wrap
            def fold(self):
                return T.lever("acc_off")

        assert M().fold() is True and not T.lever("acc_off")


def test_opendde_entry_points_run_under_its_levers():
    from tt_bio.opendde import OpenDDE

    for name in ("fold", "expand_and_refine"):
        assert getattr(OpenDDE, name).__wrapped__


def test_boltz2_folds_with_the_process_fast_switch_off(monkeypatch):
    import tt_bio.boltz2 as B

    class M:
        _levers = B.LEVERS_FAST
        use_tenstorrent = True

        @B._under_levers
        def fold(self):
            return T._FAST_MODE, T.lever("acc_off")

    monkeypatch.setattr(T, "_FAST_MODE", True)
    assert M().fold() == (False, True) and T._FAST_MODE and not T.lever("acc_off")


def test_model_levers_take_the_mode_set_unless_a_harness_names_one(monkeypatch):
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "_FAST_MODE", False)
    assert T.model_levers({"silu_f32"}, {"opm_b8"}) == {"silu_f32"}
    monkeypatch.setattr(T, "_FAST_MODE", True)
    assert T.model_levers({"silu_f32"}, {"opm_b8"}) == {"opm_b8"}
    monkeypatch.setenv("TT_BIO_LEVERS", "none")
    assert T.model_levers({"silu_f32"}, {"opm_b8"}) == frozenset()
    monkeypatch.setenv("TT_BIO_LEVERS", "normal-trimul_ibw")
    assert T.model_levers() == T.NORMAL_LEVERS - {"trimul_ibw"}


def test_trimul_levers_reach_their_kernels_only_inside_the_set():
    import tt_bio.reblock_permute as RB
    import tt_bio.trimul_tail as TTL

    assert (T._trimul_ibw_full(), TTL._epi(), RB._gate_lean()) == (False, 0, 2)
    with T.levers("trimul_ibw,trimul_tail"):
        assert (T._trimul_ibw_full(), TTL._epi(), RB._gate_lean()) == (True, 2, 2)
        assert T._trimul_in0_block_w(23, T._trimul_ibw_full()) == 23
    assert T._trimul_in0_block_w(23, T._trimul_ibw_full()) == 1


def test_bfp8_fidelity_drops_to_hifi2_only_when_both_operands_are_bfp8():
    import types
    import ttnn
    b8, bf = types.SimpleNamespace(dtype=ttnn.bfloat8_b), types.SimpleNamespace(dtype=ttnn.bfloat16)
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=True,
                                           fp32_dest_acc_en=False, packer_l1_acc=True)
    out = T.bfp8_fidelity(ckc, b8, b8)
    assert out.math_fidelity == ttnn.MathFidelity.HiFi2
    assert (out.math_approx_mode, out.fp32_dest_acc_en, out.packer_l1_acc) == (True, False, True)
    assert T.bfp8_fidelity(ckc, b8, bf) is ckc and T.bfp8_fidelity(ckc, bf, b8) is ckc
    lofi = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi)
    assert T.bfp8_fidelity(lofi, b8, b8) is lofi


def test_boltz2_mode_sets_name_only_known_levers():
    import tt_bio.boltz2 as B

    for s in (B.LEVERS_NORMAL, B.LEVERS_FAST):
        assert s <= set(T.LEVERS) and not s & T.UNGRADED_LEVERS
    wh_common = {"triatt_ln", "apb_ln", "trimul_sig6", "triatt_k1", "atom_l1", "triatt_ln_b8", "triatt_ln_b8g",
                 "dit_shard", "trimul_bres", "ie_dev", "ws_psilu", "atom_kvw", "trimul_x8", "pair_x8t", "adaln_at",
                 "pwa_heads", "dit_shoist", "dit_qbox", "dit_q128", "dit_qsplit", "dit_sdpa_rd", "dit_mask_chain",
                 "dit_mask_mcast", "dit_sig_cons", "dit_sig_bf16", "dit_bias8", "dit_tl1", "dit_cond_l1",
                 "dit_act_l1", "dit_cond_sh8", "dit_qkvf", "dit_qkvf_h2", "dit_w8", "triatt_sdpa_tail",
                 "triatt_sdpa_f32s", "triatt_tail_t_pipe", "triatt_tail_bias", "triatt_head_groups",
                 "trimul_skip_ones_mask", "trimul_t1_psig", "trimul_t2_psig", "trimul_t1_hrr", "trimul_t1_il4",
                 "trimul_t1_il4g", "trimul_t1_wstream", "trimul_t2_wmc", "atom_mod", "atom_trans_gres",
                 "atom_dit_fuse", "opm_fused", "dit_gres", "dit_gres_m2", "dit_gres_n3",
                 "dit_act_l1_tok", "dit_cond_l1_b1", "dit_fc12g_b2a_96", "pair_trans_pb",
                 "triatt_tail_wh_noc", "pair_ln", "pair_ln_hm", "apb_qkvf_bf16", "dit_chunk"}
    assert B.WH_LEVERS_FAST <= set(T.LEVERS) | T.UNGRADED_LEVERS and B.WH_LEVERS_FAST - B.LEVERS_FAST == wh_common | {
        "opm_b8cfg", "trimul_t1b8", "trimul_t1g8", "trimul_t1_fgate", "trimul_t1_fgmask", "trimul_ln_fused",
        "dit_fc123g", "dit_mask8", "dit_fc12g_fpu", "ws_lut2", "triatt_ln_w8",
        "dit_gres_64", "dit_qkvg_64", "dit_qkvg_sig", "dit_fc12g_b2a_64"}
    assert B.WH_LEVERS_NORMAL <= set(T.LEVERS) | T.UNGRADED_LEVERS and B.WH_LEVERS_NORMAL - B.LEVERS_NORMAL == wh_common | {
        "triatt_tail", "adaln_mod", "transition_ws", "ws_resid", "trimul_t2", "trimul_t1", "transition_b8",
        "dit_fc123g"}
    assert B.BH_LEVERS_NORMAL - B.LEVERS_NORMAL == {"triatt_tail", "adaln_mod", "transition_ws", "ws_resid", "atom_l1",
                                                    "dit_qkvf", "dit_qkvf_h4", "trimul_t2", "trimul_t2_psig",
                                                    "trimul_sig6", "atom_kvw", "trimul_x8", "pair_x8t", "triatt_k1",
                                                    "triatt_ln", "trimul_t1", "trimul_t1_psig", "trimul_t1_hrr",
                                                    "ws_l1dest", "ws_psilu",
                                                    "ws_lut2", "dit_shoist", "adaln_at", "triatt_tail_t_pipe",
                                                    "triatt_ln_b8", "triatt_ln_b8g", "transition_b8",
                                                    "triatt_sdpa_tail", "dit_gres", "dit_gres_n3", "dit_qbox",
                                                    "dit_shard", "dit_fc123g", "atom_mod", "dit_tl1", "dit_cond_l1",
                                                    "dit_act_l1", "pair_ln", "pair_ln_hm", "apb_qkvf_bf16", "ie_dev",
                                                    "dit_ew_f32", "dit_cond_sh8", "atom_trans_gres", "dit_bias8",
                                                    "pair_trans_pb", "diff_lanes", "dit_qsplit", "dit_sdpa_rd",
                                                    "dit_sig_cons", "dit_sig_bf16", "dit_hifi2", "dit_w8",
                                                    "dit_qkvf_h2", "triatt_lofi_sn", "dit_gres_m2", "dit_gres_96", "dit_fc12g_b2a_96",
                                                    "dit_act_l1_tok", "dit_cond_l1_b1", "opm_fused", "atom_dit_fuse",
                                                    "dit_fc12g_fpu", "dit_qkvg_104",
                                                    "trimul_t1_fgate", "trimul_t1_fgmask", "trimul_ln_fused",
                                                    "trimul_skip_ones_mask", "opm_prologue", "opm_fused_chunked",
                                                    "triatt_ln_w8", "trimul_t2_w8", "trimul_t2_wmc", "trimul_t2fold"}
    assert B.WH_LEVERS_NORMAL <= B.WH_LEVERS_FAST
    assert B.BH_LEVERS_NORMAL - B._B2_BH_FAST_DROP <= B.BH_LEVERS_FAST
    assert B.BH_LEVERS_FAST - (B.BH_LEVERS_NORMAL - B._B2_BH_FAST_DROP) == B._B2_BH_FAST_EXTRA
    assert B._B2_BH_FAST_DROP == {"dit_qkvg_104", "opm_prologue", "opm_fused_chunked", "trimul_t2_wmc", "trimul_t2fold"}
    assert not ({"diffusion_bf16", "dit_sdpa", "atom_sdpa"} & (B.LEVERS_FAST | B.WH_LEVERS_FAST | B.BH_LEVERS_FAST))


def test_boltz2_wh_fast_knobs_guardrails():
    import importlib
    import tt_bio.boltz2 as B

    forbidden_substrings = ("LOFI", "OUT_Z8", "PACK_D2H", "T1_FG_", "PF_TRACE", "MSA_TRACE", "CONF_PF_TRACE")
    for mod_name, attr, value in B._B2_WH_FAST_KNOBS:
        for bad in forbidden_substrings:
            assert bad not in attr.upper(), f"forbidden WH knob {mod_name}.{attr}"
        assert value != "LoFi", f"LoFi value in WH knob {mod_name}.{attr}"
        obj = importlib.import_module(f"tt_bio.{mod_name}")
        for part in attr.split("__")[:-1]:
            obj = getattr(obj, part)
        assert hasattr(obj, attr.split("__")[-1]), f"missing attr {mod_name}.{attr}"



def test_pxdesign_wormhole_set_names_only_known_levers():
    from tt_bio.protenix import BH_DIT_FP32_NORMAL
    from tt_bio.pxdesign.model import BH_DESIGN_LEVERS, WH_DESIGN_LEVERS

    assert BH_DESIGN_LEVERS == T.NORMAL_LEVERS | BH_DIT_FP32_NORMAL and BH_DESIGN_LEVERS <= set(T.LEVERS)
    assert WH_DESIGN_LEVERS <= set(T.LEVERS)
    assert WH_DESIGN_LEVERS - T.NORMAL_LEVERS == {"adaln_mod", "atom_kvcat", "atom_mm16", "pz_device", "dit_shoist", "dit_qsplit",
                                                   "dit_shoist_mm", "dit_step_mm", "dit_kc", "dit_mask8",
                                                   "adaln32", "atom_adaln32", "atom_frame", "dit_gres", "dit_kv_res",
                                                   "dit_mask_mcast", "edm_device", "atom_ws", "dit_adaln_m5", "dit_z16"}


def test_boltzgen_mode_sets_name_only_known_levers():
    from tt_bio.boltzgen.model.models import boltz as B

    assert B.LEVERS_NORMAL <= set(T.LEVERS) and not B.LEVERS_NORMAL & T.UNGRADED_LEVERS
    assert B.LEVERS_FAST <= set(T.LEVERS) | T.UNGRADED_LEVERS
    assert B.HOST_LEVERS == {"bg_featproc"}
    assert B.WH_LEVERS_NORMAL - B.LEVERS_NORMAL - B.HOST_LEVERS == {"atom_l1", "transition_ws", "triatt_ln", "dit_cond_steps",
                                                    "trimul_t1", "trimul_t2", "dit_pad_short", "adaln_mod", "dit_qkvf",
                                                    "dit_bpad", "dit_shard", "dit_fc123g", "apb_ln", "ws_l1dest",
                                                    "ws_resid", "trimul_t2cm", "trimul_bres", "opm_jd", "dit_kl1",
                                                    "adaln_at", "ws_psilu", "trimul_t1_psig"} | B.WH_KVW_STACK
    assert B.WH_KVW_STACK == {"atom_kvw", "ws_ln_resid", "ws_ln_t1l1", "trimul_t1split", "trimul_sig6", "trimul_x8",
                              "pair_x8t"}
    assert B.WH_LEVERS_NORMAL <= set(T.LEVERS) | T.UNGRADED_LEVERS
    # The trunk group left both Blackhole sets on 2026-11-02: graded against TT_BIO_LEVERS=none the shipped stack cost
    # design_iptm 0.041 normal / 0.040 fast, and the trunk group is the group both the seed-cluster bootstrap and the
    # refold-only re-run convict. Wormhole keeps its own, separately graded, trunk levers.
    assert B.BH_LEVERS_NORMAL - B.LEVERS_NORMAL - B.HOST_LEVERS == {"dit_qkvf", "dit_pad_short", "dit_bpad",
                                                  "dit_shard", "dit_fc123g", "adaln_mod", "dit_shoist", "atom_l1",
                                                  "opm_jd", "trimul_bres"}
    assert B.BH_LEVERS_NORMAL <= set(T.LEVERS) | T.UNGRADED_LEVERS
    assert B.WH_LEVERS_FAST - B.LEVERS_FAST - B.HOST_LEVERS == {"atom_l1", "trimul_bres", "trimul_t1", "trimul_t2", "transition_ws",
                                                "triatt_ln", "dit_cond_steps", "dit_qkvf", "dit_chunk", "dit_pad_short",
                                                "dit_bpad", "dit_shard", "dit_fc123g", "apb_ln", "ws_l1dest", "ws_resid",
                                                "trimul_t2cm", "opm_jd", "dit_kc", "adaln_at", "dit_kl1",
                                                "trimul_sig6", "triatt_ln_b8", "triatt_ln_b8g", "trimul_t1w8",
                                                "ws_psilu", "trimul_t1_psig"} | B.WH_KVW_STACK
    assert B.BH_LEVERS_FAST - B.LEVERS_FAST - B.HOST_LEVERS == {"atom_l1", "dit_qkvf", "dit_chunk", "dit_pad_short",
                                                "dit_bpad", "dit_shard", "dit_fc123g", "dit_shoist", "atom_kvw", "adaln_at"}
    assert B.BH_LEVERS_FAST <= set(T.LEVERS) | T.UNGRADED_LEVERS
    assert B.WH_LEVERS_FAST <= set(T.LEVERS) | T.UNGRADED_LEVERS


def test_protenix_family_normal_set():
    from tt_bio.opendde import BH_ATOM, BH_DIT, BH_NORMAL_BXF2X, BH_NORMAL_LEVERS, BH_S15, BH_S15B, BH_S16, BH_S3, BH_S5, BH_S6, BH_S7, BH_S8, BH_S8P, BH_S9, BH_TRUNK, BH_X8_N, NORMAL_LEVERS as DDE, WH_APB, WH_DIT_N, WH_PVD_N, WH_S2, WH_X8_N
    from tt_bio.protenix import BRES_NORMAL, NORMAL_LEVERS, T2_TAIL, TRIATT_LN, WS_CHAIN

    assert DDE == NORMAL_LEVERS | WS_CHAIN | T2_TAIL | TRIATT_LN | BRES_NORMAL | {"ws_resid", "ws_resid2", "trimul_t1w8", "dit_bpad", "inproj_split", "trimul_t1_dram", "transition_b8", "ws_b8_plain", "pz_device", "dit_mod16", "triatt_q10", "triatt_k1", "ws_psilu", "trimul_t1_psig", "trimul_t1_c512", "apb_cat", "dit_z16", "dit_mask16", "dit_qbox", "dit_qkvf", "dit_rec_k"} | WH_S2 | WH_DIT_N | WH_X8_N | WH_PVD_N and DDE <= set(T.LEVERS) | T.UNGRADED_LEVERS
    assert WH_S2 == {"dit_shoist", "atom_mm16", "dit_mask_chain", "dit_kc"} and WH_S2 - {"dit_kc"} <= BH_DIT
    assert BH_NORMAL_LEVERS == (DDE - WS_CHAIN - WH_APB - {"dit_z16", "dit_mask16", "dit_kc"} - WH_X8_N - WH_PVD_N) | {"trimul_bres_bh", "trimul_t1_il4", "trimul_t1_wstream", "trimul_t2_wmc", "ws_hsplit_wmc", "triatt_tail_wmc", "triatt_tail_t_pipe", "dit_mask_mcast"} | BH_S15 | BH_S15B | BH_S16 | BH_DIT | BH_TRUNK | BH_S9 | BH_ATOM | BH_X8_N | BH_NORMAL_BXF2X
    assert BH_S15B == {"dit_kv_res"}
    assert BH_S16 == {"dit_lean", "triatt_sdpa_tail"}
    assert BH_S15 == {"triatt_pack_grid", "triatt_stream", "trimul_t1_big", "triatt_tail_pg", "dit_mask_bf16", "dit_adaln_m5"}
    assert BH_S3 == {"dit_hifi2", "dit_step_mm", "triatt_tail_free", "triatt_head_groups", "ws_hsplit"}
    assert BH_S5 == BH_S3 | {"small_mm"}
    assert BH_S6 == BH_S5 | {"pz_rows_dev", "apb_qkvg", "atom_adaln32"}
    assert BH_S7 == BH_S6 | {"dit_shoist_mm", "dit_gres"}
    assert BH_S8 == BH_S7 | {"atom_ws", "atom_kvcat", "ws_hsplit_mmred", "triatt_tail_zt"}
    assert BH_S8P == BH_S8 | {"dit_mmgate"}
    assert BH_S9 == BH_S8P | {"atom_gres"}
    # Normal trunk at HiFi3 on both chips: HiFi2 put BH 9W3L in a low-ipTM mode.
    assert "trunk_hifi3" in BH_NORMAL_LEVERS and "trunk_hifi2" not in BH_NORMAL_LEVERS | DDE
    assert BH_NORMAL_LEVERS <= set(T.LEVERS) | T.UNGRADED_LEVERS
    assert NORMAL_LEVERS - T.NORMAL_LEVERS == {"transition_ws", "ws_l1acc", "trimul_t1_c256", "trimul_t1_c384"}


def test_protenix_v2_normal_takes_t2_tail(monkeypatch):
    import torch
    from tt_bio.protenix import (BH_NORMAL_DROP, BH_PAIR_NORMAL, BH_V2_FAST, BH_V2_NORMAL, BRES_NORMAL, DIT_SEAM_FAST, FAST_LEVERS, GIN_W8_FAST, NORMAL_LEVERS, OPM_B8CFG_FAST, QSPLIT_NORMAL, T1W8_FAST, WH_PAIR_FAST, WH_PAIR_NORMAL,
                                 T2_TAIL, SHOIST_FAST, DIT_MM_WH, T1_PSIG, TRIATT_Q10_WH, TRIATT_K1, TRIATT_LN, TRIATT_LN_B8_FAST, WH_V2_FAST, WH_V2_NORMAL, WS_CHAIN, WS_FAST, WS_RESID_NORMAL,
                                 WS_NORMAL, X8_WH, APB_BH_FAST, APB_SDPA_WH, PWA_HEADS_WH, mode_levers)

    def ck(c_z):
        return {"layernorm_z_cycle.weight": torch.zeros(c_z)}

    assert T2_TAIL <= set(T.LEVERS) and not T2_TAIL <= NORMAL_LEVERS
    monkeypatch.setattr(T, "_FAST_MODE", False)
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    assert WS_CHAIN == {"ws_chain"}
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    assert (mode_levers(ck(256)) == (NORMAL_LEVERS | T2_TAIL | WS_CHAIN | QSPLIT_NORMAL | BRES_NORMAL | TRIATT_LN | WS_RESID_NORMAL | BH_V2_NORMAL
                                     | BH_PAIR_NORMAL | T1_PSIG | TRIATT_K1) - BH_NORMAL_DROP)
    assert "trimul_t2cm" not in mode_levers(ck(256)) and {"trimul_x8", "pair_x8t", "trimul_t1g8"} <= mode_levers(ck(256))
    assert mode_levers(ck(128)) == NORMAL_LEVERS
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    assert (mode_levers(ck(256))
            == NORMAL_LEVERS | T2_TAIL | WS_CHAIN | QSPLIT_NORMAL | TRIATT_LN | TRIATT_K1 | BRES_NORMAL | WS_RESID_NORMAL | WH_V2_NORMAL | WH_PAIR_NORMAL | DIT_MM_WH | T1_PSIG | TRIATT_Q10_WH | X8_WH | APB_SDPA_WH | PWA_HEADS_WH)
    assert mode_levers(ck(128)) == NORMAL_LEVERS
    monkeypatch.setattr(T, "_FAST_MODE", True)
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    assert mode_levers(ck(256)) == FAST_LEVERS | BH_V2_FAST | APB_BH_FAST | SHOIST_FAST | DIT_SEAM_FAST | T1_PSIG | TRIATT_K1
    assert mode_levers(ck(128)) == FAST_LEVERS
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    assert (mode_levers(ck(256)) == FAST_LEVERS - {"trimul_t1_c256"} | TRIATT_LN | TRIATT_K1 | WS_FAST | TRIATT_LN_B8_FAST | GIN_W8_FAST
            | T1W8_FAST | OPM_B8CFG_FAST | WH_PAIR_FAST | WH_V2_FAST | X8_WH | DIT_SEAM_FAST | SHOIST_FAST | DIT_MM_WH | T1_PSIG | TRIATT_Q10_WH | APB_SDPA_WH | PWA_HEADS_WH)
    assert mode_levers(ck(128)) == FAST_LEVERS - {"trimul_t1_c256"}
    assert (TRIATT_LN | TRIATT_K1 | WS_FAST | TRIATT_LN_B8_FAST | GIN_W8_FAST | T1W8_FAST | OPM_B8CFG_FAST | WH_PAIR_FAST | WH_V2_FAST | SHOIST_FAST
            | BRES_NORMAL | WS_RESID_NORMAL | QSPLIT_NORMAL | WH_V2_NORMAL | WH_PAIR_NORMAL | BH_V2_NORMAL | BH_PAIR_NORMAL | DIT_MM_WH | T1_PSIG | TRIATT_Q10_WH | DIT_SEAM_FAST | X8_WH | APB_SDPA_WH | PWA_HEADS_WH <= set(T.LEVERS))


def test_protenix_fast_set_takes_t1_c256(monkeypatch):
    from tt_bio.protenix import FAST_LEVERS, NORMAL_LEVERS

    assert FAST_LEVERS - T.FAST_LEVERS == {"trimul_t1_c256"} and FAST_LEVERS <= set(T.LEVERS)
    monkeypatch.setattr(T, "_FAST_MODE", True)
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    assert T.model_levers(NORMAL_LEVERS, FAST_LEVERS) == FAST_LEVERS


def test_protenix_wormhole_fast_set_drops_t1_c256():
    from tt_bio.protenix import FAST_LEVERS, WH_FAST_LEVERS

    assert FAST_LEVERS - WH_FAST_LEVERS == {"trimul_t1_c256"}


def test_opendde_fast_set_names_only_known_levers():
    from tt_bio.opendde import BH_DIT, BH_FAST_BXF2X, BH_FAST_BXF3X, BH_FAST_DIT17, BH_FAST_LEVERS, BH_FAST_NK, BH_TRUNK, BH_X8_F, FAST_LEVERS, WH_DIT, WH_FAST_G11, WH_FAST_LEVERS, WH_FAST_S2, WH_FAST_W2, WH_PVD_F, WH_X8
    from tt_bio.protenix import WS_CHAIN, WS_FAST

    assert FAST_LEVERS <= set(T.LEVERS) and {"trimul_b8in", "trimul_t2w"} | WS_CHAIN <= FAST_LEVERS and "dit_b8" not in FAST_LEVERS
    assert WH_FAST_LEVERS - FAST_LEVERS == {"trimul_t1_c384", "trimul_t1_c512", "triatt_ln", "apb_ln", "triatt_k1", "ws_resid2", "trimul_t1w8", "dit_bpad", "inproj_split", "trimul_t1_dram", "pz_device", "dit_mod16", "triatt_q10", "trunk_hifi2", "bres_ta_hifi3",
                                                "triatt_ln_b8", "triatt_ln_b8g", "ws_psilu", "trimul_t1_psig"} | WH_DIT | WH_X8 | WH_FAST_S2 | WH_PVD_F | WH_FAST_G11 | WH_FAST_W2
    assert WH_DIT < BH_DIT
    assert WH_X8 == {"trimul_x8", "pair_x8t"} <= set(T.LEVERS)
    assert BH_FAST_LEVERS == (((WH_FAST_LEVERS - WH_X8 - WH_FAST_S2 - WH_PVD_F - WH_FAST_G11 - WH_FAST_W2) | WS_FAST | {"ws_lofi", "trimul_bres_bh", "trimul_t1_c512", "trimul_t1_wstream"}
                               | BH_DIT | BH_TRUNK | BH_X8_F | BH_FAST_NK | BH_FAST_DIT17 | BH_FAST_BXF2X | BH_FAST_BXF3X)
                              - {"ws_chain", "ws_ln"})
    assert BH_FAST_LEVERS <= set(T.LEVERS) | T.UNGRADED_LEVERS


def test_triatt_k1_offers_the_one_k_rung_when_a_narrower_fused_q_fits(monkeypatch):
    # At padded 640 the widest dividing q (640) overflows L1 at k640 and q320 fits: the rung must still be offered.
    import ttnn
    monkeypatch.setattr(T, "COMPUTE_GRID_MAIN", (8, 9))
    monkeypatch.setattr(T, "lever", lambda name: name == "triatt_k1")
    assert T._tri_att_k_chunks(640, 640, 12, 32, ttnn.bfloat16) == (640, 160)
    monkeypatch.setattr(T, "TRIATT_K1_ANY_Q", False)
    assert T._tri_att_k_chunks(640, 640, 12, 32, ttnn.bfloat16) == (160,)


def test_lofi_levers_are_inert_on_wormhole(monkeypatch):
    """LoFi hangs Wormhole chips (spd-fasthang 10-08, OpenFold3 9PCQ 10-20), so no set or arm turns it on there."""
    import ttnn
    from tt_bio import triatt_sdpa
    base = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4)
    with T.levers("lofi,triatt_lofi,ws_lofi"):
        monkeypatch.setattr(T, "is_wormhole", lambda: True)
        assert not T.lofi_allowed()
        assert T.lpx_compute_kernel_config(base) is base
        assert triatt_sdpa._ckc(None) == triatt_sdpa._CKC_DEFAULT
        monkeypatch.setattr(T, "is_wormhole", lambda: False)
        assert T.lpx_compute_kernel_config(base).math_fidelity == ttnn.MathFidelity.LoFi
        assert triatt_sdpa._ckc(None) == triatt_sdpa._CKC_LOFI


def test_trunk_hifi2_runs_hifi3_on_wormhole(monkeypatch):
    """A HiFi2 trunk matmul hangs Wormhole chips (jf-abag-hang 11-07), so trunk_hifi2 falls back to HiFi3 there."""
    import ttnn
    base = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    monkeypatch.setattr(T, "_TRUNK_MATH_FIDELITY", "")
    with T.levers("trunk_hifi2"):
        monkeypatch.setattr(T, "is_wormhole", lambda: True)
        assert T.trunk_compute_kernel_config(base).math_fidelity == ttnn.MathFidelity.HiFi3
        monkeypatch.setattr(T, "is_wormhole", lambda: False)
        assert T.trunk_compute_kernel_config(base).math_fidelity == ttnn.MathFidelity.HiFi2


def test_dit_pad_short_takes_the_first_length_a_wide_chunk_divides():
    assert T.dit_bias_pad_len(512, short=True) == 512     # 256 divides it
    assert T.dit_bias_pad_len(514, short=True) == 576     # 544 is 17 tiles: 288 divides 576, the 256 grid is 768
    assert T.dit_bias_pad_len(514) == 768                 # dit_bpad (OpenDDE, Protenix) keeps the grid
    assert T.dit_bias_pad_len(1199, short=True) == 1280   # 1248 only has 96, measured slower than 1280
    assert T._dit_sdpa_chunk(T.dit_bias_pad_len(514, short=True)) == 288


def test_mode_levers_keys_the_transition_stack_on_pair_width(monkeypatch):
    """Mol-1's trunk runs at 448 (PairMixer blocks) and 320: it takes the normal-mode transition stack graded at
    those widths and the triangle attention and DiT levers it shares with Protenix-v2, plus its per-chip trimul set; its --fast is that set plus MOL1_WH_FAST / MOL1_BH_FAST, and on Blackhole the
    L3 set it now carries a --fast grade for, and the one-width checkpoints keep
    their sets."""
    import torch
    from tt_bio.protenix import (MOL1_BH, MOL1_BH_FAST, MOL1_BH_FAST_UNGRADED, MOL1_BH_L3, MOL1_BH_L3_DROP,
                                MOL1_WH, MOL1_WH_FAST,
                                 NORMAL_LEVERS, WIDE_NORMAL, WS_NORMAL, Trunk, mode_levers)

    tr = "pairformer_stack.blocks.{}.pair_transition.layernorm1.weight"
    mol1 = {"layernorm_z_cycle.weight": torch.zeros(448), "confidence_head." + tr.format(0): torch.zeros(448),
            **{tr.format(i): torch.zeros(448 if i < 8 else 320) for i in range(48)}}
    assert Trunk._pair_widths(mol1) == {448, 320}
    assert Trunk._pair_widths({tr.format(0): torch.zeros(256)}) == {256}
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    for wh in (False, True):
        monkeypatch.setattr(T, "is_wormhole", lambda wh=wh: wh)
        monkeypatch.setattr(T, "_FAST_MODE", False)
        base = NORMAL_LEVERS | WIDE_NORMAL | (MOL1_WH if wh else MOL1_BH)
        normal = base if wh else (base | MOL1_BH_L3) - MOL1_BH_L3_DROP
        assert mode_levers(mol1) == normal and WIDE_NORMAL >= WS_NORMAL
        assert mode_levers({tr.format(0): torch.zeros(128)}) == NORMAL_LEVERS
        monkeypatch.setattr(T, "_FAST_MODE", True)
        assert mode_levers(mol1) == (base | MOL1_WH_FAST if wh else
                                    (base | MOL1_BH_L3 | MOL1_BH_FAST) - (MOL1_BH_L3_DROP | MOL1_BH_FAST_UNGRADED))
        if not wh:   # a lever graded in normal mode only is in the normal set and out of the fast one
            assert MOL1_BH_FAST_UNGRADED <= normal and not MOL1_BH_FAST_UNGRADED & mode_levers(mol1)
            assert {"trimul_t1b8_near", "opm_prologue", "opm_fused_chunked", "relp_gather",
                    "trimul_t1_wstream", "ws_hsplit_wmc", "triatt_tail_pg", "triatt_stream",
                    "ws_lofi", "trimul_t1_lofi", "trimul_bres_lofi", "trimul_t2_lofi"} <= mode_levers(mol1)
            assert "relp_gather" in normal


def test_signed_spec_edits_the_models_own_set(monkeypatch):
    """`+lever` / `-lever` is the model's graded set with that edit; `normal+lever` stays the shared set."""
    from tt_bio import tenstorrent as T
    own = T.NORMAL_LEVERS | {"transition_ws"}
    monkeypatch.setattr(T, "_FAST_MODE", False)
    monkeypatch.setenv("TT_BIO_LEVERS", "+opm_b8-opm_jd")
    assert T.model_levers(normal=own) == own - {"opm_jd"} | {"opm_b8"}
    monkeypatch.setenv("TT_BIO_LEVERS", "normal+opm_b8")
    assert T.model_levers(normal=own) == T.NORMAL_LEVERS | {"opm_b8"}
    monkeypatch.delenv("TT_BIO_LEVERS")
    assert T.model_levers(normal=own) == own
    assert T.parse_levers("+opm_b8") == {"opm_b8"}


def test_ws_lut2_and_ws_opt_are_blackhole_only(monkeypatch):
    """`WS_OPT` stays off on Wormhole while opt-in `ws_lut2` (SFPLUTFP32 via ADDR_MOD_3+base) emits WS_SILU_LUT2."""
    from tt_bio import pair_swiglu_ws as PWS
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    seen = {}
    monkeypatch.setattr(PWS, "_run", lambda *a, **kw: seen.update(defines=a[4]))
    PWS.pair_swiglu(None, None, None, silu_poly=3, pack_silu=True, resid=object())
    keys = {k for k, _ in seen["defines"]}
    assert "WS_SILU_LUT2" in keys
    assert not (keys & {"WS_PSILU_NOSTALL", "WS_STAGGER", "WS_MERGE_RD", "WS_RD_PACE"})
    seen.clear()
    PWS.pair_swiglu(None, None, None, pack_silu=True, resid=object())
    keys = {k for k, _ in seen["defines"]}
    assert not (keys & {"WS_PSILU_NOSTALL", "WS_STAGGER", "WS_MERGE_RD", "WS_RD_PACE", "WS_SILU_LUT2"})


def test_dit_cond_l1_cfg_grids_and_guards(monkeypatch):
    """`dit_cond_l1` picks a kb=2 2D mcast ProgramConfig across BH 11x10/12x10/13x10 grids at B=8 S=512
    and declines narrow batches, Wormhole, `dit_cond_grid`, and shapes exceeding the 1 MB CB reserve."""
    import types
    import ttnn

    def make_dt(gx, gy):
        dt = object.__new__(T.DiffusionTransformer)
        dt.atom_level = False
        dt.dim = 768
        dt.device = types.SimpleNamespace(compute_with_storage_grid_size=lambda: ttnn.CoreCoord(gx, gy))
        return dt

    def fake_s(b, s, d=768):
        return types.SimpleNamespace(dtype=ttnn.bfloat16, shape=(b, s, d), padded_shape=(b, s, d))

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    monkeypatch.setattr(T, "_l1_fits", lambda nbytes, mult=1.0, reserve=0:
                        (nbytes / 120) * mult + reserve <= 1461760)
    with T.levers("dit_cond_l1,adaln_mod"):
        for gx, gy, exp_gx in ((11, 10, 8), (12, 10, 12), (13, 10, 12)):
            cfg = make_dt(gx, gy)._cond_l1_cfg(fake_s(8, 512))
            assert cfg is not None
            assert cfg.in0_block_w == 2
            assert int(cfg.compute_with_storage_grid_size.x) == exp_gx
            assert int(cfg.compute_with_storage_grid_size.y) == gy
            assert cfg.per_core_M % cfg.out_subblock_h == 0
            assert cfg.per_core_N % cfg.out_subblock_w == 0
        # Narrower batches and oversized wide shapes decline cleanly
        assert make_dt(12, 10)._cond_l1_cfg(fake_s(1, 512)) is None
        assert make_dt(12, 10)._cond_l1_cfg(fake_s(8, 384)) is None
        assert make_dt(12, 10)._cond_l1_cfg(fake_s(8, 768)) is None
        monkeypatch.setattr(T, "is_wormhole", lambda: True)
        assert make_dt(12, 10)._cond_l1_cfg(fake_s(8, 512)) is None
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.levers("dit_cond_l1,dit_cond_grid,adaln_mod"):
        assert make_dt(12, 10)._cond_l1_cfg(fake_s(8, 512)) is None


def test_dit_w8_and_dit_qkvf_h2_in_bh_normal_and_triatt_lofi_tail(monkeypatch):
    import tt_bio.boltz2 as B2
    assert {"dit_hifi2", "dit_w8", "dit_qkvf_h2"} <= frozenset(T.LEVERS)
    # Graded on Boltz-2 Blackhole normal only (88 paired folds on both the 11-complex and cropped-512 sets,
    # state/bzg/DITSTEPPREC.md), so they stay out of every shared cross-model set and Wormhole sets.
    # dit_mask8 and triatt_lofi remain Blackhole --fast-only.
    assert {"dit_hifi2", "dit_w8", "dit_qkvf_h2"} <= T.UNGRADED_LEVERS
    assert not ({"dit_hifi2", "dit_w8", "dit_qkvf_h2"} & (T.FAST_LEVERS | T.NORMAL_LEVERS))
    assert {"dit_hifi2", "dit_w8", "dit_qkvf_h2"} <= B2.BH_LEVERS_NORMAL - B2._B2_BH_FAST_DROP <= B2.BH_LEVERS_FAST
    assert {"dit_mask8", "triatt_lofi"} <= B2.BH_LEVERS_FAST
    assert not ({"dit_mask8", "triatt_lofi"} & B2.BH_LEVERS_NORMAL)
    assert "triatt_lofi" not in B2.WH_LEVERS_FAST
    assert {"dit_w8", "dit_qkvf_h2"} <= B2.WH_LEVERS_FAST
    # Verify triatt_sdpa_tail selects LoFi only when triatt_lofi + lofi_allowed()
    import tt_bio.triatt_sdpa_tail as TST
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    seen = []
    monkeypatch.setattr(TST, "_dram_tile", lambda *a, **kw: True)
    monkeypatch.setattr(TST, "core_groups", lambda g, h: [(0, 0)])
    monkeypatch.setattr(TST, "plan_chunks", lambda s, b, n: [(0, s)])
    monkeypatch.setattr(TST, "_build", lambda *a, **kw: seen.append(a[12]) or None)
    import types
    t = types.SimpleNamespace(shape=(1, 4, 32, 32), padded_shape=(1, 4, 32, 32), dtype=T.ttnn.bfloat16,
                              memory_config=lambda: types.SimpleNamespace(buffer_type=T.ttnn.BufferType.DRAM),
                              buffer_address=lambda: 1, device=lambda: None)
    wo = types.SimpleNamespace(shape=(128, 128), padded_shape=(128, 128), dtype=T.ttnn.bfloat16,
                               memory_config=lambda: types.SimpleNamespace(buffer_type=T.ttnn.BufferType.DRAM),
                               buffer_address=lambda: 2, device=lambda: None)
    TST._CACHE.clear()
    with T.levers(()):
        TST.sdpa_tail(t, t, t, t, t, wo, t, t, 1.0)
    with T.levers("triatt_lofi"):
        TST.sdpa_tail(t, t, t, t, t, wo, t, t, 1.0)
    TST._CACHE.clear()
    assert seen[0][0] == T.ttnn.MathFidelity.HiFi2
    assert seen[1][0] == T.ttnn.MathFidelity.LoFi

def test_dit_gres_mm_120core_transpose_selection(monkeypatch):
    """On BH 12x10 for mt in [100, 130] and (kt, nt) in ((32, 24), (48, 24)), `dit_gres_mm` uses
    120-core `(13, 4, 2, 1, 2)` with `transpose=False`; Wormhole, B=1, and oversized shapes keep `transpose=True`."""
    import types
    from tt_bio import mm_gres

    calls = []
    monkeypatch.setattr(mm_gres, "matmul_gate_add",
                        lambda x, w, b, g, r, blk, grid, ckc, **kw: calls.append((blk, kw.get("transpose", True))) or object())
    monkeypatch.setattr(T, "COMPUTE_GRID_MAIN", (12, 10))
    mk = lambda shp: types.SimpleNamespace(padded_shape=shp)

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.levers("dit_gres,dit_gres_n3"):
        T.dit_gres_mm(mk((8, 512, 1024)), mk((1024, 768)), object(), object(), None, True)
        T.dit_gres_mm(mk((8, 512, 1536)), mk((1536, 768)), object(), object(), None, True)
        T.dit_gres_mm(mk((1, 512, 1024)), mk((1024, 768)), object(), object(), None, True)
        T.dit_gres_mm(mk((8, 768, 1024)), mk((1024, 768)), object(), object(), None, True)
    assert calls == [
        ((13, 4, 2, 1, 2), False),
        ((13, 4, 2, 1, 2), False),
        ((4, 4, 3, 1, 3), True),
        ((4, 4, 3, 1, 3), True),
    ]
    calls.clear()
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.levers("dit_gres,dit_gres_n3"):
        T.dit_gres_mm(mk((8, 512, 1024)), mk((1024, 768)), object(), object(), None, True)
    assert calls == [((2, 1, 4, 1, 4), True)]


def test_weighted_rigid_align_3d_bmm_matches_einsum():
    """Fast 3D `torch.bmm` path in `weighted_rigid_align` matches the general `einsum` path bit-for-bit."""
    import torch
    from tt_bio.boltz2 import weighted_rigid_align

    g = torch.Generator().manual_seed(42)
    true_c = torch.randn(8, 256, 3, generator=g)
    pred_c = torch.randn(8, 256, 3, generator=g)
    mask = (torch.rand(8, 256, generator=g) > 0.1).float()
    w = torch.rand(8, 256, generator=g) + 0.1
    # 4D forces the general einsum path; 3D exercises the bmm fast path (with and without precomputed_w)
    ref = weighted_rigid_align(true_c.unsqueeze(0), pred_c.unsqueeze(0), w.unsqueeze(0), mask.unsqueeze(0)).squeeze(0)
    fast = weighted_rigid_align(true_c, pred_c, w, mask)
    wm = (mask * w).unsqueeze(-1)
    fast_pre = weighted_rigid_align(true_c, pred_c, w, mask, precomputed_w=(wm, wm.sum(dim=-2, keepdim=True)))
    assert torch.allclose(fast, ref, atol=1e-6, rtol=1e-6)
    assert torch.equal(fast, fast_pre)



def test_diff3_levers_are_named_boltz2_only_and_blackhole_only():
    """The four B=8 diffusion levers (kl-diff3) are graded on Boltz-2's Blackhole fold, so they are named
    in Boltz-2's own Blackhole sets and kept out of every shared set."""
    from tt_bio import boltz2

    diff3 = {"dit_ew_f32", "dit_sparse_a2t", "dit_cond_sh8", "atom_trans_gres"}
    assert diff3 <= frozenset(T.LEVERS)
    assert diff3 <= T.UNGRADED_LEVERS and not diff3 & (T.NORMAL_LEVERS | T.FAST_LEVERS)
    assert diff3 - {"dit_sparse_a2t"} <= boltz2.BH_LEVERS_NORMAL
    assert diff3 - {"dit_sparse_a2t"} - boltz2._B2_BH_FAST_DROP <= boltz2.BH_LEVERS_FAST
    assert {"dit_cond_sh8", "atom_trans_gres"} <= boltz2.WH_LEVERS_NORMAL <= boltz2.WH_LEVERS_FAST
    assert not ({"dit_ew_f32", "dit_sparse_a2t"} & (boltz2.WH_LEVERS_NORMAL | boltz2.WH_LEVERS_FAST))
    # dit_bias8 (kl-sdpadiff) is graded on the same fold and named the same way.
    assert "dit_bias8" in T.UNGRADED_LEVERS & boltz2.BH_LEVERS_NORMAL & boltz2.WH_LEVERS_NORMAL
    # Ungated until fixed: it collapses some cropped 512-token inputs (state/bzg/MAINGRADE.md).
    assert "dit_sparse_a2t" not in boltz2.BH_LEVERS_FAST


def test_triatt_lofi_sn_lever(monkeypatch):
    """`triatt_lofi_sn` lowers SDPA fidelity only on the starting-node variant (`ending is False`),
    stays in Boltz-2's Blackhole sets only, and stays off on Wormhole or for callers without `ending`."""
    import types
    from tt_bio import boltz2, triatt_sdpa_tail as TST

    assert "triatt_lofi_sn" in T.LEVERS and "triatt_lofi_sn" in T.UNGRADED_LEVERS
    assert "triatt_lofi_sn" not in (T.NORMAL_LEVERS | T.FAST_LEVERS)
    assert "triatt_lofi_sn" in boltz2.BH_LEVERS_NORMAL and "triatt_lofi_sn" in boltz2.BH_LEVERS_FAST
    assert "triatt_lofi_sn" not in (boltz2.WH_LEVERS_NORMAL | boltz2.WH_LEVERS_FAST)

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.levers("triatt_lofi_sn"):
        assert T.triatt_lofi_on(False) is True
        assert T.triatt_lofi_on(True) is False
        assert T.triatt_lofi_on(None) is False
    with T.levers("triatt_lofi"):
        assert all(T.triatt_lofi_on(e) is True for e in (False, True, None))
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.levers("triatt_lofi_sn"):
        assert T.triatt_lofi_on(False) is False

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    seen = []
    monkeypatch.setattr(TST, "_dram_tile", lambda *a, **kw: True)
    monkeypatch.setattr(TST, "core_groups", lambda g, h: [(0, 0)])
    monkeypatch.setattr(TST, "plan_chunks", lambda s, b, n: [(0, s)])
    monkeypatch.setattr(TST, "_build", lambda *a, **kw: seen.append(a[12][0]) or None)
    t = types.SimpleNamespace(shape=(1, 4, 32, 32), padded_shape=(1, 4, 32, 32), dtype=T.ttnn.bfloat16,
                              memory_config=lambda: types.SimpleNamespace(buffer_type=T.ttnn.BufferType.DRAM),
                              buffer_address=lambda: 1, device=lambda: None)
    wo = types.SimpleNamespace(shape=(128, 128), padded_shape=(128, 128), dtype=T.ttnn.bfloat16,
                               memory_config=lambda: types.SimpleNamespace(buffer_type=T.ttnn.BufferType.DRAM),
                               buffer_address=lambda: 2, device=lambda: None)
    with T.levers("triatt_lofi_sn"):
        for ending in (False, True, None):
            TST._CACHE.clear()
            TST.sdpa_tail(t, t, t, t, t, wo, t, t, 1.0, ending=ending)
    TST._CACHE.clear()
    assert seen == [T.ttnn.MathFidelity.LoFi, T.ttnn.MathFidelity.HiFi2, T.ttnn.MathFidelity.HiFi2]


def test_atom_fuse_and_opm_fused_levers(monkeypatch):
    """`opm_fused`, `atom_dit_fuse`, and `atom_sdpa_frame` are registered levers absent from shared sets;
    the graded pair is in Boltz-2's Blackhole and Wormhole normal (and so fast) sets while
    `atom_sdpa_frame` stays opt-in. `opm_fused` picks the Wormhole L1 budget on WH and rejects non-tile-aligned sizes."""
    from tt_bio import boltz2, opm_fused as OF

    new_levers = {"opm_fused", "atom_dit_fuse", "atom_sdpa_frame"}
    assert new_levers <= frozenset(T.LEVERS)
    assert new_levers <= T.UNGRADED_LEVERS
    assert not new_levers & (T.NORMAL_LEVERS | T.FAST_LEVERS)
    assert new_levers & boltz2.WH_LEVERS_NORMAL == {"opm_fused", "atom_dit_fuse"}
    assert "atom_sdpa_frame" not in boltz2.WH_LEVERS_FAST
    assert new_levers & boltz2.BH_LEVERS_NORMAL == {"opm_fused", "atom_dit_fuse"}
    assert "atom_sdpa_frame" not in boltz2.BH_LEVERS_FAST

    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    assert OF._l1_budget() == OF._WH_L1_BUDGET
    assert OF.eligible(None, None, None, None, None, 512, 512, 128) == "nodev"
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    assert OF._l1_budget() == OF._L1_BUDGET
    assert OF.eligible(None, None, None, None, None, 512, 512, 128) == "nodev"
    class _Dummy:
        def device(self):
            return object()
    assert OF.eligible(_Dummy(), None, None, None, None, 507, 507, 128) == "align"


def test_dit_lp_w8_selects_bfp8_weights_with_bf16_acts_and_fp32_acc_on_blackhole(monkeypatch):
    import ttnn
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    for dt in (ttnn.float32, ttnn.bfloat16):
        monkeypatch.setattr(T, "lever", lambda n: n in {"dit_lp_w8", "dit_hifi2", "dit_qkv16"})
        lp = T.dit_lowp(dt, ckc)
        assert lp is not None
        assert lp.w == ttnn.bfloat8_b and lp.act == ttnn.bfloat16 and lp.out == dt
        assert lp.ckc.math_fidelity == ttnn.MathFidelity.HiFi2 and lp.ckc.fp32_dest_acc_en is True
        assert lp.k1 is True and lp.qkv == ttnn.bfloat16
        monkeypatch.setattr(T, "lever", lambda n: n in {"dit_lp_w8", "dit_lofi"})
        lp_lo = T.dit_lowp(dt, ckc)
        assert lp_lo.ckc.math_fidelity == ttnn.MathFidelity.LoFi and lp_lo.ckc.fp32_dest_acc_en is True
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(T, "lever", lambda n: n == "dit_lp_w8")
    assert T.dit_lowp(ttnn.bfloat16, ckc) is None


def test_paircond_relp_from_feats_matches_one_hot_linear_for_bf16_and_fp32():
    import types, torch, ttnn
    import tt_bio.protenix as P
    torch.manual_seed(7)
    Ns, Nw, cz = 19, 32, 64
    feats = {
        "asym_id": torch.tensor([0]*7 + [1]*6 + [2]*6),
        "residue_index": torch.tensor([0,1,2,3,4,5,6, 0,1,2,2,3,4, 0,1,2,3,4,5]),
        "entity_id": torch.tensor([0]*7 + [0]*6 + [1]*6),
        "sym_id": torch.tensor([0]*7 + [1]*6 + [0]*6),
        "token_index": torch.arange(Ns),
    }
    w = torch.randn(cz, 139) * 0.25
    stub = types.SimpleNamespace(
        _w={"diffusion_module.diffusion_conditioning.relpe.linear_no_bias.weight": w},
        _paircond_relp_pack_codes=lambda code, pdt: P.Protenix._paircond_relp_pack_codes(stub, code, pdt),
    )
    oh = torch.nn.functional.pad(P.Protenix._generate_relp(feats), (0, 0, 0, Nw - Ns, 0, Nw - Ns))

    idx_b, tab_b = P.Protenix._paircond_relp_from_feats(stub, feats, Nw, ttnn.bfloat16)
    ref_b = (oh @ w.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    assert torch.equal(tab_b[idx_b.long()], ref_b)

    idx_f, hi, lo = P.Protenix._paircond_relp_from_feats(stub, feats, Nw, ttnn.float32)
    ref_f = oh @ w.float().t()
    got_f = hi[idx_f.long()].float() + lo[idx_f.long()].float()
    assert float((got_f - ref_f).abs().max()) < 2e-5
