"""Card-free unit tests for Wormhole T1 levers (trimul_t1_lofi, t1_ln_nogb, trimul_t1_xn8)."""
import torch

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R


def test_t1_levers_registered_and_dropped_in_training():
    for name in ("trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8"):
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name in R.TRAIN_DROPS


def test_t1_host_weights_fold_gamma_exact_fp64():
    gen = torch.Generator().manual_seed(42)
    K, H, C = 384, 256, 384
    g_in = torch.randn(K, 2 * H, generator=gen, dtype=torch.bfloat16)
    p_in = torch.randn(K, 2 * H, generator=gen, dtype=torch.bfloat16)
    g_out = torch.randn(K, C, generator=gen, dtype=torch.bfloat16)
    gamma = (1.2 + 0.4 * torch.randn(K, generator=gen)).to(torch.bfloat16)
    xn = torch.randn(2, 16, K, generator=gen, dtype=torch.bfloat16)

    wp_f, wg_f, wgo_f = TT.t1_host_weights(g_in, p_in, g_out, ln_w=gamma)
    assert tuple(wp_f.shape) == (2 * H, K)
    assert tuple(wg_f.shape) == (2 * H, K)
    assert tuple(wgo_f.shape) == (K, C)

    xn_g = xn.double() * gamma.double().view(1, 1, K)
    ref_p = xn_g @ p_in.double()
    ref_g = xn_g @ g_in.double()
    ref_o = xn_g @ g_out.double()

    got_p = xn.double() @ wp_f.double().t()
    got_g = xn.double() @ wg_f.double().t()
    got_o = xn.double() @ wgo_f.double()

    for got, ref in ((got_p, ref_p), (got_g, ref_g), (got_o, ref_o)):
        rel = float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        assert rel < 1e-6


def test_t1_cb_plan_nogb_xn8_ln_batch_fits_wh_l1():
    wh_l1 = 1_499_136
    # tri_in: nogb drops c_8/c_9, t1_lnf=1 shrinks c_17 to Mb, xn8 halves c_1
    bf, f32 = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                            plan=(1, 8), stats=False, ln_batch=4, no_gb=1, t1_lnf=1)
    bf_ids = {i for i, _ in bf}
    assert 8 not in bf_ids and 9 not in bf_ids
    f32_map = dict(f32)
    assert f32_map[17] == 4
    b_in = TT.t1_cb_bytes(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                          plan=(1, 8), ln_batch=4, no_gb=1, t1_lnf=1, xn8=True)
    assert b_in < 0.85 * wh_l1

    # tri_out (stats=True): folded gamma drops the gamma/beta CBs (c_8, c_9) and shrinks tmp (c_17) to 1 tile
    bf_s, f32_s = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                                plan=(1, 8), stats=True, ln_batch=2, no_gb=1, t1_lnf=2)
    assert 8 not in {i for i, _ in bf_s} and 9 not in {i for i, _ in bf_s}
    assert dict(f32_s)[17] == 1
    assert TT._t1_ln_batch_mb(2, 8, False, True, False, no_gb=1) == 2
    assert TT._t1_ln_batch_mb(2, 8, False, True, False, no_gb=0) == 0
