"""L1 central finite-difference validation of tt_bio.train.rfd4_ae_objective in float64,
plus a deliberately broken arm that must fail."""

from __future__ import annotations

import numpy as np
import pytest

from tt_bio.rfd4 import ae_fold as AF
from tt_bio.train import objectives, rfd4_ae_objective as ae_obj


def _make_batch(seed: int = 7, B: int = 2, N: int = 8):
    rng = np.random.default_rng(seed)
    tab = AF.tables()
    ram = tab["atom_mask"].numpy()
    pad = np.ones((B, N), dtype=bool)
    pad[0, -2:] = False
    ic = np.zeros((B, N), dtype=bool)
    ic[1, 0] = True
    sll = np.ones((B, N), dtype=bool)
    sll[1, -1] = False
    res = np.ones((B, N), dtype=bool)
    res[0, 1] = False
    rt = rng.integers(1, 25, size=(B, N), dtype=np.int64)
    rt[~pad] = 0
    atom37_mask = ram[rt] & (rng.random((B, N, 37)) > 0.2)
    atom37_mask[..., 1] = pad
    coords = rng.normal(0.0, 5.0, size=(B, N, 37, 3))
    batch = {
        "padding_mask": pad,
        "is_in_context_conditioning": ic,
        "supports_local_latent": sll,
        "is_resolved_mask": res,
        "residue_type": rt,
        "atom37_mask": atom37_mask,
        "coords": coords,
    }
    outputs = {
        "mean": rng.normal(0.0, 0.5, size=(B, N, AF.LATENT)),
        "log_scale": rng.normal(-0.2, 0.3, size=(B, N, AF.LATENT)),
        "coors_nm": rng.normal(0.0, 0.5, size=(B, N, 37, 3)),
        "seq_logits": rng.normal(0.0, 1.0, size=(B, N, AF.N_RES)),
        "atom_presence_logits": rng.normal(0.0, 1.0, size=(B, N, 37)),
    }
    return batch, outputs, ram


def _central_fd_check(fn, x: np.ndarray, analytic: np.ndarray, *, eps: float = 1e-6, samples: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    flat_x = x.ravel()
    flat_g = analytic.ravel()
    idxs = rng.choice(flat_x.size, size=min(samples, flat_x.size), replace=False)
    max_err = 0.0
    for idx in idxs:
        xp = flat_x.copy()
        xm = flat_x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (fn(xp.reshape(x.shape)) - fn(xm.reshape(x.shape))) / (2.0 * eps)
        g = flat_g[idx]
        denom = max(abs(fd), abs(g), 1e-8)
        err = abs(fd - g) / denom
        if err > max_err:
            max_err = err
    return max_err


def test_objective_registered():
    assert "rfd4-ae" in objectives.names()
    assert objectives.objective("rfd4-ae").fn is ae_obj.rfd4_ae_loss


@pytest.mark.parametrize("struct_type", ["l2", "l1", "l12"])
@pytest.mark.parametrize("balanced_fraction", [0.0, 0.25])
def test_rfd4_ae_objective_central_fd_l1(struct_type, balanced_fraction):
    batch, outputs, ram = _make_batch(seed=11)
    total, losses, grads = ae_obj.rfd4_ae_loss(
        outputs,
        batch,
        ram,
        kl_weight=1.0,
        struct_type=struct_type,
        balanced_fraction=balanced_fraction,
    )
    assert np.isfinite(total) and total > 0.0
    for key in ("mean", "log_scale", "coors_nm", "seq_logits", "atom_presence_logits"):
        def _eval(val, k=key):
            out2 = dict(outputs)
            out2[k] = val
            t, _, _ = ae_obj.rfd4_ae_loss(
                out2,
                batch,
                ram,
                kl_weight=1.0,
        struct_type=struct_type,
                balanced_fraction=balanced_fraction,
            )
            return t

        eps = 1e-5
        err = _central_fd_check(_eval, outputs[key], grads[key], eps=eps, samples=32, seed=17)
        assert err < 1e-5, f"{key} ({struct_type}, bf={balanced_fraction}): max rel err {err:.3e}"


def test_rfd4_ae_objective_broken_arm_fails():
    """L3 control: a deliberately corrupted analytic gradient must fail the FD bar."""
    batch, outputs, ram = _make_batch(seed=23)
    _, _, grads = ae_obj.rfd4_ae_loss(outputs, batch, ram)
    broken = grads["coors_nm"] * 0.5  # deliberately wrong scale
    def _eval(val):
        out2 = dict(outputs)
        out2["coors_nm"] = val
        t, _, _ = ae_obj.rfd4_ae_loss(out2, batch, ram)
        return t

    err = _central_fd_check(_eval, outputs["coors_nm"], broken, eps=1e-6, samples=32, seed=29)
    assert err > 0.1, f"broken arm should have failed FD check, got {err:.3e}"
