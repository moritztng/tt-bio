"""RFD4's HiFi2 levers on bmm_res and the triangle tail take effect only where `hifi2_allowed`.

On Wormhole a HiFi2 matmul in those two kernels can leave one core's unpacker waiting forever (prod OpenDDE hangs
11-07; batched RFD4 design calls 11-29, 9 of 11 processes at 4 x 224 tokens). No device.
"""
import pytest

ttnn = pytest.importorskip("ttnn")
from tt_bio import tenstorrent as E, trimul_tail as T


@pytest.mark.parametrize("allowed", [False, True])
def test_tail_gemm_hifi2_follows_the_gate(monkeypatch, allowed):
    monkeypatch.setattr(T, "T2_HIFI2", False)
    monkeypatch.setattr(T, "_lever", lambda name: name == "trimul_tail_hifi2")
    monkeypatch.setattr(E, "hifi2_allowed", lambda: allowed)
    key = next(iter(T.T2_HIFI2_KEYS))
    assert T.t2_mm_fid(*key, gate=False) == (ttnn.MathFidelity.HiFi2 if allowed else None)


@pytest.mark.parametrize("allowed", [False, True])
def test_bmm_res_hifi2_follows_the_gate(monkeypatch, allowed):
    monkeypatch.setattr(E, "lever", lambda name: name == "trimul_bres_hifi2")
    monkeypatch.setattr(E, "hifi2_allowed", lambda: allowed)
    monkeypatch.setattr(E, "_TRIMUL_EINSUM_FID", None)
    base = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True)
    got = E._trimul_bres_ckc(base).math_fidelity
    assert got == (ttnn.MathFidelity.HiFi2 if allowed else ttnn.MathFidelity.HiFi3)
