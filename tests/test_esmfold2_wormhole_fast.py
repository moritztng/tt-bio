"""ESMFold2's ESMC-6B is block-fp8 on Wormhole for every loader caller, in both modes.

The bf16 ESMC-6B (~12.8 GB) does not fit a Wormhole chip's 12 GiB: a worker path (perf_regression, a
server) that loaded it in normal precision died in the allocator with TT_FATAL on the 0.15.0 gate's
Wormhole perf leg. The fold's lever set still follows the mode (fold_levers).
"""
import sys
import types

import pytest

pytest.importorskip("ttnn")


@pytest.mark.parametrize("wormhole,fast,lm_b8", [(True, False, True), (False, False, False),
                                                  (False, True, True), (True, True, True)])
def test_wormhole_lm_is_bfp8_in_both_modes(monkeypatch, wormhole, fast, lm_b8):
    from tt_bio import esmfold2_runtime as rt
    from tt_bio import tenstorrent

    class Model:
        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

        def eval(self):
            return self

    mod = types.ModuleType("modeling_esmfold2")
    mod.ESMFold2Model = Model
    monkeypatch.setitem(sys.modules, "tt_bio._vendor.esmfold2_hf.modeling_esmfold2", mod)
    monkeypatch.setattr(rt, "is_wormhole", lambda: wormhole)
    built = {}
    monkeypatch.setattr(rt, "patch_esmfold2", lambda model, **k: built.update(k) or model)
    monkeypatch.setattr(tenstorrent, "_FAST_MODE", False)
    # The loader reserves the diffusion trace region by opening the device: a CPU test opens none
    # (on a host without a card arch_name() reads "invalid" and the open raised, rel-b5a33aabf).
    monkeypatch.setattr(tenstorrent, "get_device", lambda **k: None)
    rt.load_ttnn_esmfold2(fast=fast)
    # The LM's weight format follows the arch, the mode follows the caller; `_FAST_MODE` stays off
    # (esmfold2_runtime.fold_scope).
    assert built["lm_b8"] is lm_b8 and built["fast"] is fast
    assert tenstorrent._FAST_MODE is False


@pytest.mark.parametrize("wormhole", [True, False])
def test_mode_sets_per_arch(monkeypatch, wormhole):
    from tt_bio import esmfold2_runtime as rt, tenstorrent
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(rt, "is_wormhole", lambda: wormhole)
    normal_set = rt.fold_levers(False).split("+")
    assert "trimul_gin_hifi2" in normal_set
    # Both archs' normal mode runs the pair SwiGLU kernel (bnwg); Wormhole's adds the LM combine.
    assert "transition_ws" in normal_set and "ws_resid" in normal_set
    assert ("ef2_lm_combine" in normal_set) is wormhole
    # Fast-only: trimul_b8in on both archs, so a Wormhole --fast fold is not the normal one; ws_lofi on Blackhole
    # only (LoFi hangs Wormhole chips).
    fast_set = rt.fold_levers(True).split("+")
    assert "ws_resid" in fast_set and fast_set.count("trimul_gin_hifi2") == 1
    assert ("ws_lofi" in fast_set) is not wormhole and "ws_lofi" not in normal_set
    assert "trimul_b8in" in fast_set and "trimul_b8in" not in normal_set
    # pair_bfp8z (z8 trunk) is --fast only on both archs; Wormhole normal stays bf16 z.
    assert "pair_bfp8z" in fast_set and "pair_bfp8z" not in normal_set
    # trimul_x8 failed Wormhole's normal bar alone (gx8en); with pair_x8t it passes both bars there (gs).
    assert all((n in normal_set) is wormhole for n in ("trimul_x8", "pair_x8t"))
    assert all(n in fast_set for n in ("trimul_x8", "pair_x8t"))
    # The T1/T2 trimul stack (without trimul_t1g8 on WH normal, keeping g_out bf16) passes all four
    # normal-bar sets on Wormhole (spd-m-esmfold-8 w42+w43, 88f ef2f_full PASS) as well as Blackhole.
    t12 = ("trimul_t1", "trimul_t1_c256", "trimul_t1w8", "trimul_t1_psig", "trimul_t2", "trimul_t2cm")
    assert all(n in fast_set for n in t12)
    assert all(n in normal_set for n in t12)
    # trimul_t1g8 rides T1 in --fast on both arches (t1gfg on BH, g1 on WH) and stays off normal.
    assert "trimul_t1g8" in fast_set and "trimul_t1g8" not in normal_set
    # Wormhole's normal mode takes the --fast trimul pair too (wnsg), Blackhole's does not.
    normal = tenstorrent.parse_levers(rt.fold_levers(False))
    assert all((n in normal) is wormhole for n in ("trimul_t2fold", "trimul_gin_w8"))
    # The ef2_* levers ride both sets on both archs. ef2_msa_ffn failed Blackhole's normal bar (bmg) only;
    # ef2_opm_proj is Blackhole-only (no-op on Wormhole, woab).
    for fast in (False, True):
        names = rt.fold_levers(fast).split("+")
        assert "ef2_relpos_lookup" in names and "ef2_bit_draw" in names and "ef2_pair_init" in names
        assert ("ef2_msa_ffn" in names) is (fast or wormhole)
        assert ("ef2_opm_proj" in names) is not wormhole
        assert len(names) == len(set(names))
    # qk_rope_heads in the LM failed ESMFold2's normal bar on Wormhole (qrn) and passed the fast one (qrf).
    # Blackhole keeps the LM as it folded before ESMC took the Wormhole LM path there (no fold graded yet).
    assert "lm_qk_chain" in normal_set and "lm_qk_chain" not in fast_set
    # The legacy LM gate multiply is graded on ESMC's embeddings only; ESMFold2 keeps binary_ng.
    assert "lm_gate_ng" in normal_set and ("lm_gate_ng" in fast_set) is wormhole
    assert "lm_sdpa_stock" in normal_set and "lm_sdpa_stock" in fast_set
    assert "lm_ln_stock" in normal_set and "lm_ln_stock" in fast_set
    assert all((n in normal_set) is not wormhole and n not in fast_set for n in ("lm_k64", "lm_linear"))
    # The fused token-DiT attention passed the fast bar on both archs (dsg, bqkg) and the normal bar on both (bqng,
    # wqng); its hoisted conditioning (dsq2) on Wormhole only.
    assert "dit_qkvf" in fast_set and "dit_qkvf" in normal_set
    # dit_shoist is Wormhole-only: on Blackhole its static CBs clash with the dit_act_l1 placement and
    # throw inside the sampler on a 512-residue fold (artifacts/bxf-esmf/land/bisect.log).
    assert "dit_shoist" in fast_set and "dit_shoist" not in normal_set
    assert ("trunk_hifi2" in fast_set) is wormhole and "trunk_hifi2" not in normal_set
    # ef2_atom_rope is an exact permutation matmul and atom_l1 is placement only, so both ride every set on
    # both archs (_WH_EXTRA, _BH_EXTRA).
    assert all(n in fast_set and n in normal_set for n in ("ef2_atom_rope", "atom_l1"))
    # Full ESMFold2 (model.msa_encoder is not None) WH normal adds _WH_FULL_NORMAL_EXTRA (w76g PASS);
    # ESMFold2-Fast (full=False) stays unchanged.
    full_normal = rt.fold_levers(False, full=True).split("+")
    assert len(full_normal) == len(set(full_normal))
    wh_full_only = ("trimul_t1_or", "trimul_t1_wstream", "trimul_t1_il4", "trimul_t1_fgate",
                    "trimul_t1b8", "trimul_t1b8_il16", "trimul_sig6",
                    "pair_trans_pb", "pair_trans_pb_wh_norm")
    assert all((n in full_normal) is wormhole for n in wh_full_only)
    assert all(n not in normal_set for n in wh_full_only)
    assert "pair_trans_pb_wh_norm" not in fast_set
    # Size-gated WH normal stacks (spd-m-esmfold-8 w105a/w106a/w107g) and WH --fast n4t1 stack (w105b/w106g).
    wh_s512_only = ("dit_shoist", "dit_gres_64", "dit_fc12g_b2a_64", "dit_fc12g_fpu", "dit_qkvg_64", "dit_qkvg_sig")
    wh_gt512_only = ("trimul_t2pk", "t2_ln_nogb", "t2_pk_mb4", "t2_retile_batch", "t2_rt_alias", "t2_ln_fold_gb")
    wh_n4t1 = ("ef2_atom_a2t_relu", "ef2_atom_gather_emb", "ef2_atom_sparse_bmm", "ef2_step_rm",
               "t1_ln_nogb", "trimul_t1_hrr", "trimul_t1b8_near", "trimul_ln_fused")
    wh_ef2f_s512_only = ("trimul_t1_or", "trimul_t1_wstream", "trimul_t1_il4", "trimul_t1_fgate",
                         "trimul_t1b8", "trimul_t1b8_il16", "trimul_t1b8_near")
    for full_flag in (False, True):
        s512_set = rt.fold_levers(False, full=full_flag, seq_len=512).split("+")
        gt512_set = rt.fold_levers(False, full=full_flag, seq_len=768).split("+")
        assert len(s512_set) == len(set(s512_set))
        assert len(gt512_set) == len(set(gt512_set))
        if wormhole:
            assert all(n in s512_set and n not in gt512_set for n in wh_s512_only)
            assert all(n in gt512_set and n not in s512_set for n in wh_gt512_only)
            if not full_flag:
                assert all(n in s512_set and n not in gt512_set for n in wh_ef2f_s512_only)
            else:
                assert "trimul_t1b8_near" not in s512_set and "trimul_t1b8_near" not in gt512_set
        else:
            assert all(n not in s512_set and n not in gt512_set for n in wh_s512_only)
    if wormhole:
        assert all(n in fast_set for n in wh_n4t1)
    assert ("trimul_bres_wh_dram" in fast_set) is wormhole
    assert ("trimul_bres_wh_dram" in normal_set) is wormhole
    # Blackhole's --fast group (_BH_FAST_EXTRA). It passed the fast bar on both accuracy sets, 11 complexes x
    # 5 seeds x 5 samples (pLDDT +0.0012 [-0.0030, +0.0057] on the 512-token set, -0.0043 [-0.0082, -0.0001] on the full set, bar 0.03), and FAILED
    # the normal bar on both (512 pose median 2.487 A against 1.859 A; full pLDDT -0.0089, CI [-0.0130,
    # -0.0049], bar 0.005), with two repair subsets failing four more legs. So it is fast-only, and Blackhole
    # --normal keeps the string main folds today.
    # Shared --fast group (promoted to Wormhole --fast in spd-m-esmfold-8 after passing both 11x4x5 fast-bar sets).
    # ef2_conf_flat shifted ef2f 256 pLDDT 0.9454 -> 0.9453 in w38-ef2f256-bisect2 and stays --fast only.
    shared_fast_only = ("ef2_dev_pair_state", "ef2_dev_lm_dropout", "trimul_t2_psig", "trimul_sig_lut2",
                        "ef2_conf_flat")
    assert all(n in fast_set for n in shared_fast_only)
    assert all(n not in normal_set for n in shared_fast_only)
    # Bit-exact WH normal stack (spd-m-esmfold-8 w38).
    wh_normal_exact = ("ef2_keep_mul", "ef2_conf_rm", "ef2_atom_a2t_relu", "ef2_atom_sparse_bmm",
                       "ef2_atom_gather_emb", "dit_qsplit", "dit_gres", "dit_gres_96", "adaln_at", "ef2_step_rm")
    if wormhole:
        assert all(n in normal_set for n in wh_normal_exact)
    # WH --fast wave 13+15+38 additions (trimul_sig6 stays --fast only; ws_ln_resid/ws_ln_t1l1/t2_sbw4/trimul_t2_wmc
    # also ride WH normal after spd-m-esmfold-8 w42+w43 passed all four normal-bar sets).
    if wormhole:
        assert all(n in fast_set and n in normal_set for n in ("ws_ln_resid", "ws_ln_t1l1", "t2_sbw4", "trimul_t2_wmc"))
        assert "trimul_sig6" in fast_set and "trimul_sig6" not in normal_set
        wh_norm_extra = ("ef2_atom_rms_adaln", "ef2_atom_qknorm_rope", "ef2_atom_out_res",
                         "ef2_atom_ffn_fused", "ef2_disto_lane", "ef2_cond_pair_ws")
        assert all(n in normal_set for n in wh_norm_extra)
        assert all(n in fast_set for n in wh_norm_extra)
        assert "ef2_atom_l1" in fast_set and "ef2_atom_l1" not in normal_set
        wh_dit5 = ("dit_w8", "dit_hifi2", "dit_mask8", "dit_qkvf_h2", "ef2_coda2_b8")
        assert all(n in fast_set for n in wh_dit5)
        assert all(n not in normal_set for n in wh_dit5)
        assert "ws_lut2" in fast_set and "ws_lut2" not in normal_set
        wh_ef2f_3x = (
            "dit_gres_64", "dit_fc12g_b2a_64", "dit_fc12g_fpu", "dit_qkvg_64", "dit_qkvg_sig",
            "trimul_t1_or", "trimul_t2pk", "t2_ln_fold_gb", "t2_sig_lut2",
            "trimul_t1_wstream", "trimul_t1_il4", "ef2_atom_adaln_qkv_rope",
        )
        assert all(n in fast_set for n in wh_ef2f_3x)
        assert all(n not in normal_set for n in wh_ef2f_3x)
        assert all(n not in fast_set for n in ("ef2_edm_fused", "ef2_edm_device", "ef2_persist_trace"))
    else:
        # t2_sbw4 rides BH --fast since bxf-esmf-3x T2PK stack; stays out of BH normal.
        assert "t2_sbw4" in fast_set and "t2_sbw4" not in normal_set
    # trimul_t2m lost to plain T2 once trimul_bres fed the tail (wtm) and rides no set.
    assert all("trimul_t2m" not in rt.fold_levers(f).split("+") for f in (False, True))
    # trimul_bres is bit-exact in ESMFold2 folds on both archs and rides every set.
    assert all("trimul_bres" in rt.fold_levers(f).split("+") for f in (False, True))


def test_wh_fast_knob_scope_saves_and_restores(monkeypatch):
    from tt_bio import bmm_res, esmfold2_runtime as rt, pair_swiglu_ws, trimul_tail
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(rt, "is_wormhole", lambda: True)
    orig_nb = trimul_tail.T1_NB
    orig_lnf = trimul_tail.T1_LN_FUSED
    orig_inj = rt.EF2_INJECT_FUSE
    orig_ws_lnf = pair_swiglu_ws.WS_LN_FAST
    orig_dts = bmm_res.DRAM_TAIL_SPLIT
    orig_t2pk_rot = trimul_tail.T2PK_ROT
    orig_t2pk_in = trimul_tail.T2PK_IN
    orig_t2pk_ts = trimul_tail.T2PK_TAIL_SPLIT
    orig_t2_mr = trimul_tail.T2_MR_ALIAS
    orig_t2_xc = trimul_tail.T2_XC_P_ALIAS
    orig_t2_dv = trimul_tail.T2_DROP_VAR
    orig_t1_zil = trimul_tail.T1_ZIL
    orig_t1_wpt = trimul_tail.T1_WPAIR_TRID
    orig_lm_cf = rt.WH_LM_COMB_FOLD
    with rt.fold_scope(True):
        assert trimul_tail.T1_NB == {(12, 16, 12): 8, (8, 16, 8): 8}
        assert trimul_tail.T1_GOUT_FL == 4
        assert trimul_tail.T1_FGD == 4
        assert trimul_tail.T1_ZPRE == 4
        assert trimul_tail.T1_ZIL == 1
        assert trimul_tail.T1_WPAIR_TRID == 1
        assert trimul_tail.T1_LN_FUSED == 3
        assert trimul_tail.T2_LN_FUSED == 3
        assert trimul_tail.T2PK_IN == 4
        assert trimul_tail.T2_MR_ALIAS == 1
        assert trimul_tail.T2_XC_P_ALIAS == 1
        assert trimul_tail.T2_DROP_VAR == 1
        assert trimul_tail.T2PK_TAIL_SPLIT == 4
        assert rt.EF2_INJECT_FUSE is True
        assert pair_swiglu_ws.WS_LN_FAST is True
        assert bmm_res.DRAM_TAIL_SPLIT == 8
        assert trimul_tail.T2PK_ROT is True
        assert rt.WH_LM_COMB_FOLD is True
    assert trimul_tail.T1_NB == orig_nb
    assert trimul_tail.T1_LN_FUSED == orig_lnf
    assert trimul_tail.T1_ZIL == orig_t1_zil
    assert trimul_tail.T1_WPAIR_TRID == orig_t1_wpt
    assert trimul_tail.T2PK_IN == orig_t2pk_in
    assert trimul_tail.T2PK_TAIL_SPLIT == orig_t2pk_ts
    assert trimul_tail.T2_MR_ALIAS == orig_t2_mr
    assert trimul_tail.T2_XC_P_ALIAS == orig_t2_xc
    assert trimul_tail.T2_DROP_VAR == orig_t2_dv
    assert rt.EF2_INJECT_FUSE is orig_inj
    assert pair_swiglu_ws.WS_LN_FAST is orig_ws_lnf
    assert bmm_res.DRAM_TAIL_SPLIT == orig_dts
    assert trimul_tail.T2PK_ROT is orig_t2pk_rot
    assert rt.WH_LM_COMB_FOLD is orig_lm_cf
    # Normal mode applies _WH_NORMAL_KNOBS (promoted in spd-m-esmfold-8 w42+w43; matches w42/w43 all_norm grade;
    # bit-exact T1/T2PK knobs added in w114).
    orig_t2_lnf = trimul_tail.T2_LN_FUSED
    orig_t2_gpace = trimul_tail.T2_GPACE
    orig_t1_gwr = trimul_tail.T1_GATH_WR
    with rt.fold_scope(False):
        assert trimul_tail.T1_NB == {(12, 16, 12): 8, (8, 16, 8): 4}
        assert trimul_tail.T1_GATH_WR == 2
        assert trimul_tail.T1_ZIL == 1
        assert trimul_tail.T1_WPAIR_TRID == 1
        assert trimul_tail.T1_LN_FUSED == 3
        assert trimul_tail.T2_LN_FUSED == 3
        assert trimul_tail.T2_GPACE == 2
        assert trimul_tail.T2PK_IN == 4
        assert trimul_tail.T2_MR_ALIAS == 1
        assert trimul_tail.T2_XC_P_ALIAS == 1
        assert trimul_tail.T2_DROP_VAR == 1
        assert trimul_tail.T2PK_TAIL_SPLIT == 4
        assert bmm_res.DRAM_TAIL_SPLIT == 8
        assert rt.EF2_INJECT_FUSE is True
        assert pair_swiglu_ws.WS_LN_FAST is True
    assert trimul_tail.T1_LN_FUSED == orig_lnf
    assert trimul_tail.T1_GATH_WR == orig_t1_gwr
    assert trimul_tail.T1_ZIL == orig_t1_zil
    assert trimul_tail.T1_WPAIR_TRID == orig_t1_wpt
    assert trimul_tail.T2_LN_FUSED == orig_t2_lnf
    assert trimul_tail.T2_GPACE == orig_t2_gpace
    assert trimul_tail.T2PK_IN == orig_t2pk_in
    assert trimul_tail.T2PK_TAIL_SPLIT == orig_t2pk_ts
    assert trimul_tail.T2_MR_ALIAS == orig_t2_mr
    assert trimul_tail.T2_XC_P_ALIAS == orig_t2_xc
    assert trimul_tail.T2_DROP_VAR == orig_t2_dv
    assert bmm_res.DRAM_TAIL_SPLIT == orig_dts
    assert rt.EF2_INJECT_FUSE is orig_inj
    assert pair_swiglu_ws.WS_LN_FAST is orig_ws_lnf
    # Explicit full TT_BIO_LEVERS override applies neither _WH_FAST_KNOBS nor _WH_NORMAL_KNOBS.
    monkeypatch.setenv("TT_BIO_LEVERS", "normal+trimul_b8in")
    with rt.fold_scope(True):
        assert trimul_tail.T1_LN_FUSED == orig_lnf
    with rt.fold_scope(False):
        assert trimul_tail.T2_LN_FUSED == orig_t2_lnf
        assert bmm_res.DRAM_TAIL_SPLIT == orig_dts
    # Blackhole never applies _WH_FAST_KNOBS.
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(rt, "is_wormhole", lambda: False)
    with rt.fold_scope(True):
        assert rt.EF2_INJECT_FUSE is True  # via _BH_KNOBS (ef2_bh_knobs)
    assert rt.EF2_INJECT_FUSE is orig_inj


def test_worker_reopens_untraced_device_for_esmfold2(monkeypatch):
    """bench.py/xmodel_ab.py open the chip without trace=; worker must close it before load_ttnn_esmfold2."""
    from tt_bio import esmfold2, esmfold2_runtime as rt, tenstorrent, worker

    events = []
    monkeypatch.setattr(esmfold2, "DIFFUSION_TRACE", True)
    monkeypatch.setattr(tenstorrent, "cleanup", lambda: events.append("cleanup"))
    monkeypatch.setattr(rt, "load_ttnn_esmfold2", lambda **k: events.append("load") or types.SimpleNamespace(_esmc=types.SimpleNamespace(preload=lambda: None)))

    ws = worker._WorkerState.__new__(worker._WorkerState)
    ws.accelerator = "tenstorrent"

    monkeypatch.setattr(tenstorrent, "trace_region_size", lambda: 0)
    ws.load_model({"model": "esmfold2-fast"})
    assert events == ["cleanup", "load"]

    events.clear()
    monkeypatch.setattr(tenstorrent, "trace_region_size", lambda: 32 << 20)
    ws.load_model({"model": "esmfold2-fast"})
    assert events == ["load"]

    events.clear()
    monkeypatch.setattr(tenstorrent, "trace_region_size", lambda: 0)
    monkeypatch.setattr(esmfold2, "DIFFUSION_TRACE", False)
    ws.load_model({"model": "esmfold2-fast"})
    assert events == ["load"]
