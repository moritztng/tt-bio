"""CPU regression test: `fused_tail_ln(..., moved=...)` common runtime arg alignment with T2MCAST.

`reader_moved.cpp` declares 10 buffer common args (bp, bg at 6, 7; sg, sz at 8, 9) and calls
`weight_mcast::send<10>` / `receive<10>` (mc at 10..15). When `T2_MCAST` gained `(4, 4)`
in `f94def1290`, `fused_tail_ln`'s moved branch passed only 6 buffer args before `entry["mc"]`,
shifting the multicast coordinates two words early and hanging BH and WH chips inside
`tests/test_trimul_t2m.py`. `55077f70c7` added `sg` and `sz` at 8, 9 and bumped the offset to 10.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")
from tt_bio import mm_generic as MG  # noqa: E402
from tt_bio import trimul_tail as TTL  # noqa: E402


class _FakeTensor:
    def __init__(self, shape, addr, dtype=None, layout=None, mem=None):
        self.shape = tuple(shape)
        self.padded_shape = tuple(shape)
        self._addr = addr
        self.dtype = ttnn.bfloat16 if dtype is None else dtype
        self.layout = ttnn.TILE_LAYOUT if layout is None else layout
        self._mem = ttnn.DRAM_MEMORY_CONFIG if mem is None else mem

    def buffer_address(self):
        return self._addr

    def memory_config(self):
        return self._mem

    def device(self):
        return None


def test_reader_moved_mcast_offset_matches_fused_tail_ln_r_addrs(monkeypatch):
    src = (Path(__file__).resolve().parents[1] / "tt_bio" / "kernels" / "trimul_tail_res" / "reader_moved.cpp").read_text()
    send_offs = [int(m) for m in re.findall(r"weight_mcast::send<(\d+)>", src)]
    recv_offs = [int(m) for m in re.findall(r"weight_mcast::receive<(\d+)>", src)]
    assert send_offs == [10] and recv_offs == [10], (send_offs, recv_offs)

    mc = [10, 20, 30, 40, 120, (10 << 16) | 20]
    pks = [SimpleNamespace(common_runtime_args=[]), SimpleNamespace(common_runtime_args=[])]
    monkeypatch.setattr(TTL, "T2", True)
    monkeypatch.setattr(TTL, "T2M", True)
    monkeypatch.setattr(TTL, "_CACHE", {})
    monkeypatch.setattr(TTL, "_build_t2", lambda *a, **kw: {"kernels": pks, "cbs": [], "mc": mc, "sems": []})
    monkeypatch.setattr(TTL, "_cb_room", lambda TT: 1 << 24)
    monkeypatch.setattr(TTL, "_ops", lambda: SimpleNamespace(taping=lambda: False))
    fake_tt = SimpleNamespace(
        is_wormhole=lambda: False,
        hifi2_allowed=lambda: False,
        lofi_allowed=lambda: False,
        lever=lambda name: False,
        _l1_bank_bytes=lambda: 1 << 20,
        _MM_BLOCK={(4, 4): (2, 4, 1, 2, 1)},
        get_device=lambda: None,
    )
    monkeypatch.setattr(TTL, "_tt", lambda: fake_tt)
    monkeypatch.setattr(TTL, "_tt_mod", lambda: fake_tt)
    monkeypatch.setattr(MG, "bound_mpd", lambda entry, dev, addrs: None)
    monkeypatch.setattr(MG, "descriptor", lambda entry: (object(), pks))
    monkeypatch.setattr(MG, "remember_bound_mpd", lambda entry, dev, addrs, pd: pd)
    monkeypatch.setattr(ttnn, "generic_op", lambda tensors, mpd: None)

    n, c, c_off = 128, 128, 0
    x = _FakeTensor((1, n, n, c), 1001)
    chunk = _FakeTensor((1, c, n, n), 1002)
    wp = _FakeTensor((c, c), 1003)
    g = _FakeTensor((1, n, n, c), 1004)
    resid = _FakeTensor((1, n, n, c), 1005)
    ln_w = _FakeTensor((c,), 1006)
    ln_b = _FakeTensor((c,), 1007)
    ckc = (ttnn.MathFidelity.HiFi4, False, True, False)

    out = TTL.fused_tail_ln(x, ln_w, ln_b, wp, g, resid, ckc, (10, 12), moved=(chunk, c_off))
    assert out is resid
    r_args = pks[0].common_runtime_args
    w_args = pks[1].common_runtime_args
    assert len(r_args) == 10 + len(mc), r_args
    assert r_args[:6] == [1002, 1001, 1003, 1003, 1006, 1007], r_args
    assert r_args[6:8] == [1003, 1003], r_args
    assert r_args[8:10] == [1004, 1005], r_args
    assert r_args[10:] == mc, r_args
    assert len(w_args) == 4, w_args
    assert w_args == [1004, 1005, 1005, 1005], w_args
