"""Regression guards for the 4 RFD4/RLT SPMD training parity fixes.

1. VAE reparameterization noise defaults ON in `rfd4_run` (`--no-ae-noise` opts out).
2. `prepare_heads_loss_host_tensors(..., grad_scale=1/GBS)` scales all gradient seed
   tensors linearly while keeping logged per-example loss weights invariant.
3. `B > 1` safety in `untaped_fast_scope` (`fidelity="hifi2"`, excludes `trimul_t1_stats2`
   and `trimul_t2_psig`) and in `trimul_tail._t2_psig(batch=...)`.
4. `Trunk` disables pre-fused `self.z_fused` under `training=True` so untaped recycle
   never reads stale step-0/init weights.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "tt_bio"


def _parse(rel: str) -> ast.Module:
    return ast.parse((SRC / rel).read_text(encoding="utf-8"), filename=rel)


def test_rfd4_run_defaults_ae_noise_and_hifi2_win_pre():
    """`rfd4_run.py` must default to VAE noise ON and `--win-pre-fast hifi2`."""
    src = (SRC / "train" / "rfd4_run.py").read_text(encoding="utf-8")
    assert '"--no-ae-noise", dest="ae_noise", action="store_false", default=True' in src
    assert "sample_ae_noise=bool(a.ae_noise)" in src
    assert '"--win-pre-fast", choices=("off", "hifi2", "lofi"), default="hifi2"' in src
    assert "spmd_grad_scale = compute_elastic_grad_scale(world, a.micro_bs, a.serial_accum, host_world)" in src
    assert src.count("grad_scale=spmd_grad_scale") >= 3


def test_trunk_untaped_fast_scope_and_z_fused_guards():
    """`untaped_fast_scope` defaults to `hifi2` without B>1-unsafe levers; `z_fused` off in training."""
    src = (SRC / "rfd4" / "trunk.py").read_text(encoding="utf-8")
    assert 'if not training and "pair_recycle" in self._levers else None' in src
    assert 'if tri is self.tri_out and zb is z and lever("trimul_t1_stats2"):' in src

    tree = _parse("rfd4/trunk.py")
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "untaped_fast_scope")
    kw_defaults = {a.arg: d for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)}
    assert ast.literal_eval(kw_defaults["fidelity"]) == "hifi2"
    extra_src = ast.unparse(kw_defaults["extra_levers"])
    assert "trimul_t1_stats2" not in extra_src
    assert "trimul_t2_psig" not in extra_src


def test_opt_body_d1_uses_cached_masks_and_defers_scalars_dealloc():
    """`opt_body` on `d=1` (disabled recycle params) must bind persistent cached masks instead of
    staging fresh `temp_masks` into trace `inputs` (which previously broke `share_slots_key`,
    leaked +94 MiB outside the DRAM hole, and deallocated masks immediately after non-blocking
    `execute_trace`), and must defer `scalars_dev` deallocation by one step."""
    src = (SRC / "train" / "spmd_rfd4.py").read_text(encoding="utf-8")
    assert "self._get_cached_sh_masks(slot, fl_pad)" in src
    assert 'self._get_cached_masks("rem_muon", idx, fl_t, bk.canon[0])' in src
    assert 'self._get_cached_masks("adam", idx, en_t, bk.canon[0])' in src
    assert "temp_masks" not in src
    assert "self._prev_opt_scalars_dev = scalars_dev" in src


def test_subprocess_ring_default_shm_fits_fp32_xhost():
    """`SubprocessRingReducer` default SHM arena must be >= 1280 MiB so `--ring-dtype fp32`
    (~800 MiB grads) stays 100% zero-copy instead of overflowing to pipe pickle."""
    src = (SRC / "train" / "xhost.py").read_text(encoding="utf-8")
    assert 'os.environ.get("TT_BIO_XHOST_SHM_MIB", "1280")' in src


def test_trimul_tail_t2_psig_disables_for_batch_gt_1_ast():
    """`_t2_psig` must guard `batch > 1` and all call sites must pass `batch=`."""
    tree = _parse("trimul_tail.py")
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_t2_psig")
    arg_names = [a.arg for a in fn.args.args]
    assert "batch" in arg_names
    src = (SRC / "trimul_tail.py").read_text(encoding="utf-8")
    assert "if int(batch) > 1:" in src
    assert "_t2_psig()" not in src


def test_trimul_tail_t2_psig_runtime(monkeypatch):
    """Runtime check: `_t2_psig` returns 0 whenever `batch > 1`."""
    tail = pytest.importorskip("tt_bio.trimul_tail")
    monkeypatch.setattr(tail, "T2_PSIG", 2)
    monkeypatch.setattr(tail, "_sigpoly", lambda: True)
    assert tail._t2_psig(batch=1) == 2
    assert tail._t2_psig(batch=2) == 0
    assert tail._t2_psig(batch=4) == 0


def test_prepare_heads_loss_host_tensors_grad_scale_runtime():
    """Runtime check: `grad_scale` scales grad seeds by 1/GBS without altering loss scales."""
    torch = pytest.importorskip("torch")
    hd = pytest.importorskip("tt_bio.train.rfd4_heads_device")

    n_ex, n_tok, n_pad = 4, 32, 32
    g = torch.Generator().manual_seed(0)
    ones = torch.ones((n_ex, n_tok), dtype=torch.bool)
    zeros = torch.zeros((n_ex, n_tok), dtype=torch.bool)
    ins_src = torch.full((n_ex, n_tok), -1, dtype=torch.int64)
    ins_src[:, 0] = 3
    ins_src[:, 5] = 1
    batch = {
        "x_1": {
            "bb_ca": torch.randn((n_ex, n_tok, 3), generator=g),
            "local_latents": torch.randn((n_ex, n_tok, 8), generator=g),
        },
        "x_t": {
            "bb_ca": torch.randn((n_ex, n_tok, 3), generator=g),
            "local_latents": torch.randn((n_ex, n_tok, 8), generator=g),
        },
        "t": {
            "bb_ca": torch.tensor([0.2, 0.4, 0.6, 0.8]),
            "local_latents": torch.tensor([0.1, 0.3, 0.5, 0.7]),
        },
        "padding_mask": ones,
        "is_in_context_conditioning": zeros,
        "supports_local_latent": ones,
        "is_resolved_mask": ones,
        "residue_type": torch.randint(0, 20, (n_ex, n_tok), generator=g),
        "insertion_source_idx": ins_src,
    }
    weights = {
        "bb_ca": 1.0,
        "local_latents": 1.0,
        "sequence_prediction": 0.5,
        "insertion_prediction": 0.25,
    }
    gbs = 512.0
    p1 = hd.prepare_heads_loss_host_tensors(batch, n_pad, run_seq=True, weights=weights, grad_scale=1.0)
    ps = hd.prepare_heads_loss_host_tensors(batch, n_pad, run_seq=True, weights=weights, grad_scale=1.0 / gbs)

    sig = inspect.signature(hd.prepare_heads_loss_host_tensors)
    assert "grad_scale" in sig.parameters
    assert p1["n_slots"] == 12 and ps["n_slots"] == 12
    # Packed layout: [n_ex, 12, n_pad]
    s1 = p1["packed_tok"].view(n_ex, 12, n_pad)
    ss = ps["packed_tok"].view(n_ex, 12, n_pad)
    # Invariant slots: omt_ca(0), alpha_ca(1), omt_ll(3), alpha_ll(4), safe_seq(6), seq_loss(7), safe_ins(9), ins_loss(10)
    for inv_idx in (0, 1, 3, 4, 6, 7, 9, 10):
        assert torch.equal(s1[:, inv_idx], ss[:, inv_idx])
    # Scaled grad-seed slots: gscale_ca(2), gscale_ll(5), seq_grad(8), ins_grad(11)
    for grad_idx in (2, 5, 8, 11):
        assert torch.allclose(ss[:, grad_idx], s1[:, grad_idx] / gbs, rtol=1e-5, atol=1e-7)
