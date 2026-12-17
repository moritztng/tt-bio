"""trimul_tail.t1_layout: the launches cover every [a | b] and g_out tile once, in order; off means t1_group's split."""
import pytest

from tt_bio import trimul_tail as TT

KEYS = [(16, 32, 16), (12, 24, 12), (14, 28, 14), (12, 16, 12), (8, 16, 8), (4, 8, 4)]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("lnpass", [False, True])
def test_layout_covers_every_tile(key, w8, lnpass):
    kt, ct2, ntg = key
    lay = TT.t1_layout(key, w8, lnpass)
    q = n = 0
    for q0, qn, n0, ng in lay:
        assert (q0, n0) == (q, n) and qn > 0
        q, n = q + qn, n + ng
    assert (q, n) == (ct2, ntg)
    if not lnpass:
        groups = TT.t1_plan(key, w8)[0]
        assert lay == [TT.t1_group(ct2, ntg, groups, g) for g in range(groups)]


def test_c512_takes_five_launches():
    assert [qn for _, qn, _, _ in TT.t1_layout((16, 32, 16), False, True)] == [4, 8, 8, 8, 4]
    assert len(TT.t1_layout((16, 32, 16), False, False)) == 8


def test_regroup_at_il4_takes_wider_groups(monkeypatch):
    """trimul_t1_il4g: OpenDDE v2's c_z 512 key at 4-row items fits 4 groups (8 + 8 + 8 + 8 launches); at the plan's
    own rows, or with the lever off, the plan's 8 groups and the lnpass layout stand."""
    from tt_bio import tenstorrent as T
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1461760)
    key = (16, 32, 16)
    assert TT.t1_regroup(key, False, 4) == 8 and TT.t1_regroup(key, False, 8) == 8
    with T.levers({"trimul_t1_il4g"}):
        assert TT.t1_regroup(key, False, 8) == 8
        g = TT.t1_regroup(key, False, 4)
        assert g == 4
        lay = TT.t1_layout(key, False, True, 4, True, None, g)
        assert [qn for _, qn, _, _ in lay] == [8, 8, 8, 8] and sum(ng for *_, ng in lay) == 16


def test_t1_xn_alloc_refusal_falls_back_to_ln1_zero(monkeypatch):
    """When DRAM fragmentation refuses T1's xn scratch buffer, fall back to ln1=0 (recomputing LN per group)
    with lnpass disabled rather than crashing the fold."""
    import ttnn
    from types import SimpleNamespace

    class _FakeTensor:
        def __init__(self, shape, dtype=ttnn.bfloat16):
            self.shape = tuple(shape)
            self.padded_shape = tuple(shape)
            self.dtype = dtype
            self._buf = 0x1000
        def device(self):
            return SimpleNamespace(id=lambda: 0)
        def memory_config(self):
            return ttnn.DRAM_MEMORY_CONFIG
        def buffer_address(self):
            return self._buf

    # Key (12, 24, 12) has groups > 1 (OpenDDE c_z=384). Fail on the 4th alloc (xn), after a, b, gout.
    alloc_n = {"n": 0}
    def _fake_alloc(shape, dtype, layout, dev, mem_cfg):
        alloc_n["n"] += 1
        if alloc_n["n"] == 4:
            raise RuntimeError(
                "Out of Memory: Not enough space to allocate 1321992192 B DRAM buffer across 12 banks, "
                "where each bank needs to store 110166016 B, but bank size is 1073741792 B "
                "(allocated: 591786048 B, free: 481955744 B, largest free block: 110041600 B)"
            )
        return _FakeTensor(shape, dtype)

    seen_ln1 = []
    def _fake_build(x, ln_w, ln_b, wpT, wgT, wgo, outs, grid, ckc, mask, eps, il, nb,
                    b8=False, group=0, ln1=0, xn=None, *args, **kwargs):
        seen_ln1.append((group, ln1, xn))
        k = SimpleNamespace(common_runtime_args=[])
        return {"kernels": (k, k, k), "sems": [], "cbs": [], "mc": []}

    from tt_bio import tenstorrent as T
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1461760)
    monkeypatch.setattr(TT, "t1_eligible", lambda *a, **kw: None)
    monkeypatch.setattr(TT, "T1_LN1", True)
    monkeypatch.setattr(TT, "_CACHE", {})
    monkeypatch.setattr(TT, "T1_REFUSED", set())
    monkeypatch.setattr(TT, "_build_t1", _fake_build)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", _fake_alloc)
    monkeypatch.setattr(ttnn, "ProgramDescriptor", lambda **kw: kw)
    monkeypatch.setattr(ttnn, "generic_op", lambda *a, **kw: None)
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **kw: None)

    x = _FakeTensor((1, 512, 512, 384))
    wpT = _FakeTensor((1, 1, 768, 384))
    wgT = _FakeTensor((1, 1, 768, 384))
    wgo = _FakeTensor((1, 1, 384, 384))
    ln_w = _FakeTensor((1, 1, 32, 384))
    ln_b = _FakeTensor((1, 1, 32, 384))
    out = TT.fused_in_ln(x, ln_w, ln_b, wpT, wgT, wgo, ("HiFi3", False, False, False), (8, 9))
    assert out is not None
    assert alloc_n["n"] == 4
    assert len(seen_ln1) > 1
    assert all(ln1 == 0 and xn is None for _, ln1, xn in seen_ln1)
