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
