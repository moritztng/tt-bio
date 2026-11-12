"""Card-free float64 model of the radial bond error: one rounding of the scaled coordinates r = x / sigma to a
k-bit significand, against exact float64 geometry (perf/opendde-v2/diffprec/quant_model.py).

The measured Blackhole curve (state/opendde-v2/quality/grade/bond_radial.json) is this model at bf16 plus the A100's own
~0.015 A floor, bin for bin; fp32 leaves the geometry exact to 1e-5 A at 120 A."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "quant_model", Path(__file__).resolve().parents[1] / "perf/opendde-v2/diffprec/quant_model.py")
qm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qm)


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / f"perf/opendde-v2/diffprec/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def test_dit_ref_matches_engine_host_dit():
    """dit_ref.dit is the engine host DiT (_token_dit + _dit_pair_biases) in float64, on random weights; its rounding
    hook at fp32 stays at fp32 distance and at bf16 moves the output by bf16 distance."""
    import types, torch
    pytest.importorskip("ttnn")  # tt_bio.protenix imports it; no device is opened
    import tt_bio.protenix as P
    dit_ref = _load("dit_ref")
    torch.manual_seed(0)
    nb, hd, nh, NT, ca, cs, cz = 2, 8, 4, 10, 32, 24, 16
    w = {}
    def add(k, *shape): w["diffusion_transformer." + k] = torch.randn(*shape) * 0.3
    for b in range(nb):
        A = f"blocks.{b}.attention_pair_bias."; C = f"blocks.{b}.conditioned_transition_block."
        for pre in (A + "layernorm_a.", C + "adaln."):
            add(pre + "layernorm_s.weight", cs); add(pre + "linear_s.weight", ca, cs); add(pre + "linear_s.bias", ca); add(pre + "linear_nobias_s.weight", ca, cs)
        add(A + "layernorm_z.weight", cz); add(A + "linear_nobias_z.weight", nh, cz)
        add(A + "attention.linear_q.weight", ca, ca); add(A + "attention.linear_q.bias", ca)
        for n in "kvgo": add(A + f"attention.linear_{n}.weight", ca, ca)
        add(A + "linear_a_last.weight", ca, cs); add(A + "linear_a_last.bias", ca)
        add(C + "linear_nobias_a1.weight", 2 * ca, ca); add(C + "linear_nobias_a2.weight", 2 * ca, ca); add(C + "linear_nobias_b.weight", ca, 2 * ca)
        add(C + "linear_s.weight", ca, cs); add(C + "linear_s.bias", ca)
    D = types.SimpleNamespace(_w=w, DIT_BLOCKS=nb, DIT_HEAD_DIM=hd, DIT_N_HEADS=nh)
    a, s, z, ex = torch.randn(NT, ca), torch.randn(NT, cs), torch.randn(NT, NT, cz), torch.randn(NT, NT)
    ref = P.DiffusionModule._token_dit(D, a, s, P.DiffusionModule._dit_pair_biases(D, z, ex), NT)
    got = dit_ref.dit(D, a.double(), s.double(), z, ex)
    assert float((got - ref.double()).abs().max()) < 1e-4 * float(ref.abs().max())
    rel = lambda fmt: float((dit_ref.dit(D, a.double(), s.double(), z, ex, rnd=lambda t: t.to(fmt).double())  # noqa: E731
                             - got).norm() / got.norm())
    assert rel(torch.float32) < 1e-5 and rel(torch.bfloat16) > 1e-3
