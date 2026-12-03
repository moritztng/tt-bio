"""End-to-end RFD4 autoencoder training tests on TT device:
  - >= 5 full encoder+decoder steps with all-trainable-params-receive-non-zero-gradients guard
    (derived shift-invariant exemptions only) + broken arm FAIL
  - bit-exact checkpoint/resume (identical SHA-256 master digest & loss after resume)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tt_bio.rfd4 import ae_fold as AF
from tests.test_rfd4_ae_gradcheck import _synthetic_folded


def _make_train_batch(B: int = 1, N: int = 32, seed: int = 301) -> dict:
    rng = np.random.default_rng(seed)
    tab = AF.tables()
    ram = tab["atom_mask"].numpy()
    pad = np.ones((B, N), dtype=bool)
    pad[0, -4:] = False
    ic = np.zeros((B, N), dtype=bool)
    sll = np.ones((B, N), dtype=bool)
    res = np.ones((B, N), dtype=bool)
    rt = rng.integers(1, 21, size=(B, N), dtype=np.int64)
    rt[~pad] = 0
    atom37_mask = ram[rt] & (rng.random((B, N, 37)) > 0.15)
    atom37_mask[..., 1] = pad
    coords = rng.normal(0.0, 5.0, size=(B, N, 37, 3)).astype(np.float32)
    return {
        "padding_mask": torch.from_numpy(pad),
        "is_in_context_conditioning": torch.from_numpy(ic),
        "supports_local_latent": torch.from_numpy(sll),
        "is_resolved_mask": torch.from_numpy(res),
        "residue_type": torch.from_numpy(rt),
        "atom37_mask": torch.from_numpy(atom37_mask),
        "coords": torch.from_numpy(coords),
        "ca_coors_nm": torch.from_numpy(coords[..., 1, :] / 10.0),
    }


@pytest.mark.device
def test_rfd4_ae_5_steps_all_params_and_checkpoint_resume(tmp_path):
    from tt_bio.train.rfd4_ae_run import AETrainer

    n_layers = 2
    n_enc_feat = 64
    n_dec_feat = AF.LATENT + 3
    folded_enc = _synthetic_folded(n_layers=n_layers, n_feat=n_enc_feat, n_head=2 * AF.LATENT, seed=401)
    folded_dec = _synthetic_folded(n_layers=n_layers, n_feat=n_dec_feat, n_head=AF.N_RES + 148, seed=402)

    trainer = AETrainer(folded_enc, folded_dec, lr=1e-4)
    batch = _make_train_batch(B=1, N=32, seed=403)
    g = torch.Generator().manual_seed(404)
    enc_feats = torch.randn(1, 32, n_enc_feat, generator=g, dtype=torch.float32)
    ca_nm = batch["ca_coors_nm"].float()
    dec_feats_fn = lambda z: torch.cat([ca_nm, z], dim=-1)  # noqa: E731

    ckpt_path = tmp_path / "ae_step3.pt"
    rows = []
    for i in range(5):
        row = trainer.step(batch, enc_feats=enc_feats, dec_feats_fn=dec_feats_fn)
        assert np.isfinite(row["loss"]) and row["loss"] > 0.0
        rows.append(row)
        if i == 2:
            trainer.save_checkpoint(ckpt_path)

    exempt = trainer.assert_every_param_trained()
    assert len(exempt) == 2 * n_layers
    print(f"5-STEP PASS: loss {rows[0]['loss']:.4f} -> {rows[-1]['loss']:.4f}, params={len(trainer.masters)}, exempt={len(exempt)}")

    resumed = AETrainer(folded_enc, folded_dec, lr=1e-4)
    resumed.load_checkpoint(ckpt_path)
    r4 = resumed.step(batch, enc_feats=enc_feats, dec_feats_fn=dec_feats_fn)
    r5 = resumed.step(batch, enc_feats=enc_feats, dec_feats_fn=dec_feats_fn)
    assert r4["digest"] == rows[3]["digest"], f"Step 4 digest mismatch: {r4['digest']} != {rows[3]['digest']}"
    assert r5["digest"] == rows[4]["digest"], f"Step 5 digest mismatch: {r5['digest']} != {rows[4]['digest']}"
    assert r5["loss"] == rows[4]["loss"], f"Step 5 loss mismatch: {r5['loss']} != {rows[4]['loss']}"

    broken = AETrainer(folded_enc, folded_dec, lr=1e-4)
    broken.step(batch, enc_feats=enc_feats, dec_feats_fn=dec_feats_fn, corrupt_grad_param="encoder.L0.q")
    with pytest.raises(AssertionError, match="zero gradients"):
        broken.assert_every_param_trained()


def test_rfd4_ae_cli_dry_run_no_device():
    from click.testing import CliRunner
    from tt_bio.train.cli import TRAINABLE, train

    assert "rfd4-ae" in TRAINABLE
    res = CliRunner().invoke(train, ["--model", "rfd4-ae", "--dry-run"])
    assert res.exit_code == 0, res.output
    res_bad = CliRunner().invoke(train, ["--model", "rfd4-ae", "--train", "adapters", "--dry-run"])
    assert res_bad.exit_code != 0
