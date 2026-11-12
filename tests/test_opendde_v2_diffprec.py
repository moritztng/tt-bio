"""Card-free float64 model of the radial bond error: one rounding of the scaled coordinates r = x / sigma to a
k-bit significand, against exact float64 geometry (perf/opendde-v2/diffprec/quant_model.py).

The measured Blackhole curve (state/opendde-v2/quality/grade/bond_radial.json) is this model at bf16 plus the A100's own
~0.015 A floor, bin for bin; fp32 leaves the geometry exact to 1e-5 A at 120 A."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "quant_model", Path(__file__).resolve().parents[1] / "perf/opendde-v2/diffprec/quant_model.py")
qm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qm)


def _bonds(n=40000, length=1.5, radius=120.0, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-radius, radius, (4 * n, 3))
    a = a[np.linalg.norm(a, axis=1) < radius][:n]
    d = rng.normal(size=a.shape)
    return a, a + length * d / np.linalg.norm(d, axis=1, keepdims=True)


def test_round_sig_matches_bf16():
    import torch
    v = np.random.default_rng(1).normal(scale=8.0, size=10000)
    ref = torch.from_numpy(v).to(torch.bfloat16).double().numpy()  # bf16 = 8 significant bits, nearest-even
    got = qm.round_sig(v, 8)
    assert np.mean(got == ref) > 0.999                              # ties differ (half-away vs half-even) only


def test_bf16_error_grows_linearly_with_radius():
    a, b = _bonds()
    r, e = qm.bond_error(a, b, 8, np.zeros(3))
    rms = qm.binned_rms(r, e)
    # the error scales with the radius: |r| doubles -> the bf16 ulp doubles
    assert rms["80-120"] > 8 * rms["0-10"]
    assert 0.09 < rms["80-120"] < 0.20          # 7zj4 A100 models: 0.132; measured BH 60-80: 0.117
    assert 0.06 < rms["40-60"] < 0.09           # measured BH 0.074


def test_fp32_is_exact_against_float64():
    a, b = _bonds()
    r, e = qm.bond_error(a, b, 24, np.zeros(3))
    assert max(qm.binned_rms(r, e).values()) < 1e-5


def _pool_case(n_tok=400, seed=3):
    """Residues of 8..23 atoms spread to 120 A; the pooled feature carries absolute position (x / 16, as r does)."""
    rng = np.random.default_rng(seed)
    k = rng.integers(8, 24, n_tok)
    S = np.zeros((k.sum(), n_tok))
    S[np.arange(k.sum()), np.repeat(np.arange(n_tok), k)] = 1.0
    centre = rng.uniform(-1, 1, (n_tok, 3)) * 120.0 / np.sqrt(3)
    x = np.repeat(centre, k, 0) + rng.normal(scale=1.5, size=(k.sum(), 3))
    return S, x / 16.0, np.linalg.norm(centre, axis=1)


def test_folded_mean_pool_weight_shifts_tokens_by_radius():
    """A matmul that reads its operands at tf32 width (11 significant bits) turns a folded 1/count weight into a
    per-token scale (1 + delta): the token's pooled absolute position moves rigidly, proportional to its radius.
    Pooling with the 0/1 membership and an fp32 divide does not."""
    S, r, rad = _pool_case()
    ref = (S.T @ r) / S.sum(0)[:, None]                                   # float64 mean
    tf = lambda v: qm.round_sig(v, 11)
    folded = tf(S.T / S.sum(0)[:, None]) @ tf(r)                          # Smean folded into the matmul
    split = (S.T @ tf(r)) * np.float32(1.0) / S.sum(0)[:, None].astype(np.float32)
    err = lambda p: np.linalg.norm(p - ref, axis=1) * 16.0                # A
    far, near = rad > 80, rad < 20
    e_fold, e_split = err(folded), err(split)
    assert e_fold[far].mean() > 3 * e_fold[near].mean()                   # radial
    assert e_split[far].mean() < 0.25 * e_fold[far].mean()                # the split pool removes the radial part
