"""dit_gres_mm: `_DIT_GRES_LOFI` reaches the 10x12 branch only, never the 96-core one.

OpenDDE v2 --fast on Blackhole sets the knob. At 512 tokens and one sample (mt 16) the call takes the 96-core branch,
which was graded at the caller's fidelity.
"""
from types import SimpleNamespace

import pytest
import ttnn

from tt_bio import dit_mcast, tenstorrent as T


def _t(rows, cols):
    return SimpleNamespace(padded_shape=(1, rows * 32, cols * 32), dtype=ttnn.bfloat16,
                           device=lambda: SimpleNamespace(arch=lambda: None))


@pytest.mark.parametrize("mt,env,want", [
    (16, None, "caller"),
    (16, "1", "LoFi"),
    (32, None, "LoFi"),
    (32, "0", "caller"),
])
def test_knob_scope(monkeypatch, mt, env, want):
    seen = []

    def kernel(x, w, gate, resid, ckc, **kw):
        seen.append(ckc)
        return "out"

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    monkeypatch.setattr(T, "lever", lambda n: n in ("dit_gres", "dit_gres_96", "dit_gres_10x12", "dit_lean"))
    monkeypatch.setattr(T, "COMPUTE_GRID_MAIN", (12, 10))
    monkeypatch.setattr(T, "_DIT_GRES_LOFI", True)
    monkeypatch.setattr(T.ttnn, "init_device_compute_kernel_config", lambda *a, **k: "LoFi")
    monkeypatch.setattr(dit_mcast, "matmul_gate_add_10x12", kernel)
    monkeypatch.setattr(dit_mcast, "matmul_gate_add_8x12v3", kernel)
    if env is None:
        monkeypatch.delenv("TT_BIO_DIT_GRES_LOFI", raising=False)
    else:
        monkeypatch.setenv("TT_BIO_DIT_GRES_LOFI", env)
    assert T.dit_gres_mm(_t(mt, 48), _t(48, 24), None, _t(mt, 24), "caller", True) == "out"
    assert seen == [want]
