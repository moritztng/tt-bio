"""Low-fidelity sites (`mark_fidelity_site`): a marked module reads its compute config at the lever's fidelity
only while that lever is on, sites stack per lever, and a non-recursive mark leaves children alone. CPU only."""
import pytest

ttnn = pytest.importorskip("ttnn")
import tt_bio.tenstorrent as T  # noqa: E402


class _M(T.Module):
    def __init__(self, ckc, child=None):
        self.compute_kernel_config = ckc
        self.child = child


def _ckc():
    return ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                            fp32_dest_acc_en=True, packer_l1_acc=True)


def _with(levers, fn):
    old = T._LEVERS
    T._LEVERS = frozenset(levers)
    try:
        return fn()
    finally:
        T._LEVERS = old


def test_site_reads_lever_fidelity_only_when_on():
    c = _ckc()
    m = _M(c, child=_M(c))
    T.mark_fidelity_site(m, "atom_hifi2")
    T.mark_fidelity_site(m, "atom_lofi")
    assert _with((), lambda: m.compute_kernel_config) is c
    h2 = _with(("atom_hifi2",), lambda: m.child.compute_kernel_config)
    assert h2.math_fidelity == ttnn.MathFidelity.HiFi2 and h2.fp32_dest_acc_en and h2.packer_l1_acc
    assert _with(("atom_lofi",), lambda: m.compute_kernel_config).math_fidelity == ttnn.MathFidelity.LoFi
    # one object per (config, fidelity): program caches keep hitting
    assert _with(("atom_hifi2",), lambda: m.compute_kernel_config) is h2
    # the token DiT's lever does not reach an atom site
    assert _with(("dit_hifi2",), lambda: m.compute_kernel_config) is c


def test_non_recursive_mark_leaves_children():
    c = _ckc()
    m = _M(c, child=_M(c))
    T.mark_fidelity_site(m, "atom_hifi2", recurse=False)
    assert _with(("atom_hifi2",), lambda: m.child.compute_kernel_config) is c
    assert _with(("atom_hifi2",), lambda: m.compute_kernel_config).math_fidelity == ttnn.MathFidelity.HiFi2


def test_levers_registered_and_ungraded():
    for name in ("atom_hifi2", "atom_lofi"):
        assert name in T.LEVERS and name in T.UNGRADED_LEVERS and name in T._SITE_FIDELITY
