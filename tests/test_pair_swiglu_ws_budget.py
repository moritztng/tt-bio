"""ws_l1acc / ws_resid L1 accounting: the hidden split `weights()` picks for bf16 weights must still fit once the
fp32 accumulator CB joins, or the lever would decline silently on exactly the shapes it exists for
(Protenix c_z 256 and OpenDDE c_z 384 in normal mode). Host only: fake tensors, no device."""
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")
from tt_bio import pair_swiglu_ws as W  # noqa: E402


def _t(shape, dtype=ttnn.bfloat16, buffer_type=None):
    mc = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
                         buffer_type=ttnn.BufferType.DRAM if buffer_type is None else buffer_type)
    return SimpleNamespace(shape=shape, padded_shape=shape, dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           memory_config=lambda: mc)


def _parts(c, hidden, dtype):
    """The chunk count `weights()` chooses, from its own rule."""
    return len(W.hidden_chunks(c // 32, hidden // 32, c // 32, dtype))


@pytest.mark.parametrize("c,hidden", [(128, 512), (256, 1024), (384, 1536)])
def test_l1acc_fits_the_split_weights_picks(c, hidden):
    p = _parts(c, hidden, ttnn.bfloat16)
    h = hidden // p
    x, w12, w3 = _t([1, 64, 512, c]), _t([c, 2 * h]), _t([h, c])
    assert W._l1_bytes(c // 32, h // 32, c // 32, ttnn.bfloat16) <= W._L1_BUDGET
    assert W.eligible(x, w12, w3)
    assert W.eligible(x, w12, w3, l1acc=True)


def test_l1acc_charges_its_accumulator():
    # A shape that fits with less than one accumulator's worth of L1 to spare must decline under l1acc.
    acc = W._SW * W._tile_bytes(ttnn.float32)
    budget = W._L1_BUDGET
    try:
        W._L1_BUDGET = W._l1_bytes(4, 16, 4, ttnn.bfloat16) + acc - 1
        x, w12, w3 = _t([1, 1, 512, 128]), _t([128, 1024]), _t([512, 128])
        assert W.eligible(x, w12, w3)
        assert not W.eligible(x, w12, w3, l1acc=True)
    finally:
        W._L1_BUDGET = budget


@pytest.mark.parametrize("c,hidden", [(128, 512), (256, 1024), (384, 1536)])
def test_resid_fits_the_split_weights_picks(c, hidden):
    # ws_resid adds two row tiles of the residual; it must not push the chunk weights() chose out of L1.
    for dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
        h = hidden // _parts(c, hidden, dtype)
        x, w12, w3 = _t([1, 64, 512, c]), _t([c, 2 * h], dtype), _t([h, c], dtype)
        r = _t([1, 64, 512, c])
        assert W.eligible(x, w12, w3, resid=r, l1acc=dtype == ttnn.bfloat16)


@pytest.mark.parametrize("c,dtype,chunks", [
    (128, ttnn.bfloat16, [16]), (256, ttnn.bfloat16, [16, 16]), (256, ttnn.bfloat8_b, [32]),
    (320, ttnn.bfloat16, [12, 12, 8, 8]), (320, ttnn.bfloat8_b, [20, 20]),
    (384, ttnn.bfloat16, [12, 12, 12, 12]), (384, ttnn.bfloat8_b, [16, 16, 16]),
    (448, ttnn.bfloat16, [8] * 7), (448, ttnn.bfloat8_b, [16, 16, 12, 12])])
def test_hidden_chunks(c, dtype, chunks):
    # Ragged chunks move only Mol-1's widths (c_z 320 bf16, 448 bfp8); every other model keeps its split.
    assert W.hidden_chunks(c // 32, c // 8, c // 32, dtype) == chunks


@pytest.mark.parametrize("c", [320, 448])
def test_every_ragged_chunk_takes_the_resid_chain(c):
    # ws_resid2 needs every chunk eligible with its residuals, or ws_swiglu declines to the row-blocked path.
    for dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
        x = r = _t([1, 64, 512, c])
        for h in W.hidden_chunks(c // 32, c // 8, c // 32, dtype):
            w12, w3 = _t([c, 64 * h], dtype), _t([32 * h, c], dtype)
            acc = dtype == ttnn.bfloat16
            assert W.eligible(x, w12, w3, l1acc=acc, resid=r)
            assert W.eligible(x, w12, w3, l1acc=acc, resid=r, resid2=r)


def test_resid_must_match_the_output():
    x, w12, w3 = _t([1, 64, 512, 128]), _t([128, 1024]), _t([512, 128])
    assert W.eligible(x, w12, w3, resid=_t([1, 64, 512, 128]))
    assert not W.eligible(x, w12, w3, resid=_t([1, 64, 512, 256]))                        # wrong width
    assert not W.eligible(x, w12, w3, resid=_t([1, 64, 512, 128], ttnn.bfloat8_b))        # not bf16
    assert not W.eligible(x, w12, w3, resid=_t([1, 64, 512, 128], buffer_type=ttnn.BufferType.L1))


@pytest.mark.parametrize("wormhole", [True, False])
def test_ln_resid_budget_is_blackhole_only(monkeypatch, wormhole):
    # ws_ln_resid: ESMFold2's c_z 256 bfp8 transition with the LN prologue and x as its residual takes 1230848 B.
    # Blackhole admits it under T1's rule (0.85 of a p150a bank, 1461760 B); Wormhole keeps 1100 KiB and declines.
    from tt_bio import tenstorrent as T
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1461760)
    b8 = ttnn.bfloat8_b
    x, w12, w3 = _t([1, 512, 512, 256]), _t([256, 2048], b8), _t([1024, 256], b8)
    g = _t([1, 256])
    assert W.eligible(x, w12, w3, ln=(g, g), resid=x) is not wormhole
    assert W.eligible(x, w12, w3, ln=(g, g), resid=x, l1acc=True) is not wormhole
    # Plans without the prologue keep the shared budget on both arches.
    assert W.eligible(x, w12, w3, resid=x)
    assert W._ln_budget() == (W._L1_BUDGET if wormhole else int(0.85 * 1461760))


@pytest.mark.parametrize("on", [False, True])
def test_wh_ln_prologue_fits_c256_bfp8_under_t1_rule(monkeypatch, on):
    # Protenix-v2's --fast pair transition (c_z 256, bfp8 weights, one chunk) takes the LayerNorm prologue on a Wormhole
    # Galaxy chip (1395424 B L1 bank) only under ws_ln_t1l1; without it the norm stays a separate pass.
    from tt_bio import tenstorrent as T
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1395424)
    monkeypatch.setattr(T, "lever", lambda name: on and name == "ws_ln_t1l1")
    assert W.hidden_chunks(8, 32, 8, ttnn.bfloat8_b) == [32]
    x, w12, w3 = _t([1, 512, 512, 256]), _t([256, 2048], ttnn.bfloat8_b), _t([1024, 256], ttnn.bfloat8_b)
    g = _t([1, 256])
    monkeypatch.setattr(W, "_ln_vec_ok", lambda v, k: True)
    assert W.eligible(x, w12, w3)
    assert W.eligible(x, w12, w3, ln=(g, g)) == on
    # x + f(LN(x)) (ws_ln_resid, which ws_resid routes the pair transition to first): the residual is the raw x row
    # the prologue holds (WS_RES_X), so no residual CB joins the plan and it fits exactly where the plain prologue does.
    assert W.eligible(x, w12, w3, ln=(g, g), resid=x) == on
    assert not W.eligible(x, w12, w3, ln=(g, g), resid=_t([1, 512, 512, 256]))


@pytest.mark.parametrize("budget,dr", [(1242496, 2), (1186110, 1)])   # BH p150a LN budget; WH under ws_ln_t1l1
def test_hsplit_plan_fits_opendde_v2_transition(monkeypatch, budget, dr):
    # c_z 512, hidden 2048 in bfp8: four chunks of 16 tiles. The first core carries the LayerNorm prologue beside its
    # chunk; on Wormhole it fits only with the raw x row single-buffered.
    assert W.hidden_chunks(16, 64, 16, ttnn.bfloat8_b) == [16] * 4
    monkeypatch.setattr(W, "_ln_budget", lambda t1=False: budget)
    plan = W._hs_plan(16, 16, 16, ttnn.bfloat8_b)
    assert plan is not None and plan[2] == dr
    dx, dp, dr = plan
    assert W._hs_role_bytes("first", 16, 16, 16, ttnn.bfloat8_b, dx, dp, dr) <= budget
    assert all(W._hs_role_bytes(r, 16, 16, 16, ttnn.bfloat8_b, dx, dp) <= budget for r in ("mid", "last"))


@pytest.mark.parametrize("budget", [1242496, 1186110])
def test_hsplit_seed_plan_keeps_both_rings_double(monkeypatch, budget):
    # ws_hsplit_seed: a mid core's float32 out goes two 4-tile passes deep (16 KB more); the c_0 and partial rings stay
    # two rows deep on both chips, so the lever moves no ring depth.
    monkeypatch.setattr(W, "_ln_budget", lambda t1=False: budget)
    plan, seeded = W._hs_plan(16, 16, 16, ttnn.bfloat8_b), W._hs_plan(16, 16, 16, ttnn.bfloat8_b, seed=True)
    assert seeded == plan and plan[:2] == (2, 2)
    assert (W._hs_role_bytes("mid", 16, 16, 16, ttnn.bfloat8_b, 2, 2, seed=True)
            - W._hs_role_bytes("mid", 16, 16, 16, ttnn.bfloat8_b, 2, 2)) == 4 * 4096


def test_hsplit_eligible_on_opendde_v2_transition(monkeypatch):
    # hsplit_eligible budgets its own roles: the single-chunk kernel's LN budget (a 16-tile chunk plus the prologue,
    # over budget) must not veto it. The 2026-11-18 module A/B declined at every N on exactly that.
    # On Wormhole (unpack_to_dest_fp32_ok() == False), hsplit uses bf16 partials between cores (pm=1, no UnpackToDestFp32).
    # WH B0 also clears RISCV_DEBUG_REG_DBG_FEATURE_DISABLE after fp32 unpack-to-dest (tt-metal#36411).
    from tt_bio import tenstorrent as T
    monkeypatch.setattr(W, "_ln_budget", lambda t1=False: 1242496)
    monkeypatch.setattr(W, "_ln_vec_ok", lambda v, k: True)
    x, g = _t([1, 512, 512, 512]), _t([1, 512])
    x.device = lambda: SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=13, y=10))
    parts = [(_t([512, 1024], ttnn.bfloat8_b), _t([512, 512], ttnn.bfloat8_b))] * 4
    assert not W.eligible(x, *parts[0], ln=(g, g), resid=x)
    assert W.hsplit_eligible(x, parts, (g, g, 1e-5))
    monkeypatch.setattr(T, "unpack_to_dest_fp32_ok", lambda: False)
    assert W.hsplit_eligible(x, parts, (g, g, 1e-5))
    assert W._hs_role_bytes("mid", 16, 16, 16, ttnn.bfloat8_b, 2, 2, bf16_part=True) < W._hs_role_bytes(
        "mid", 16, 16, 16, ttnn.bfloat8_b, 2, 2, bf16_part=False)


def test_hsplit_budgets_under_t1_on_wormhole(monkeypatch):
    # OpenDDE v2's WH normal set has no ws_ln_t1l1; hsplit's own plan still budgets under T1's rule (1186110 B on a Galaxy
    # chip), where the first core fits with the raw x row single-buffered. Other prologue plans keep _L1_BUDGET.
    from tt_bio import tenstorrent as T
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1395424)
    monkeypatch.setattr(T, "lever", lambda name: False)
    assert W._ln_budget() == W._L1_BUDGET
    assert W._ln_budget(t1=True) == 1186110
    assert W._hs_plan(16, 16, 16, ttnn.bfloat8_b)[2] == 1


@pytest.mark.parametrize("gx,gy,n", [(11, 10, 4), (8, 8, 4), (13, 10, 4), (11, 10, 3), (8, 8, 2), (11, 3, 4)])
def test_hs_layout_wmc_bands_hold_one_chunk_a_row(gx, gy, n):
    """ws_hsplit_wmc: as many groups as the raster layout, every core once, and in the band rows every core of row
    b * n + j holds chunk j (one multicast a row). OpenDDE v2 on a 110-core Blackhole: 22 band groups + 5 raster ones."""
    raster, ridle = W.hs_layout(gx, gy, n)
    bands, bidle = W.hs_layout(gx, gy, n, wmc=True)
    assert len(bands) == len(raster) == gx * gy // n
    flat = [c for g in bands for c in g] + bidle
    assert sorted(flat) == sorted((x, y) for x in range(gx) for y in range(gy))
    nb = gy // n
    for g in bands[:gx * nb]:
        assert [c[1] % n for c in g] == list(range(n)) and len({c[0] for c in g}) == 1


def test_gres_eligible_declines_on_wormhole(monkeypatch):
    """WS_GRES unpacks fp32 resid/gate via UnpackToDestFp32, which corrupts outputs on Wormhole."""
    from tt_bio import tenstorrent as T
    x = _t([5, 1, 128, 128], ttnn.bfloat16)
    w12, w3 = _t([128, 512], ttnn.bfloat16), _t([256, 128], ttnn.bfloat16)
    r = _t([5, 1, 128, 128], ttnn.float32)
    g = _t([1, 1, 128, 128], ttnn.float32)
    monkeypatch.setattr(T, "unpack_to_dest_fp32_ok", lambda: True)
    assert W.gres_eligible(x, w12, w3, r, g)
    monkeypatch.setattr(T, "unpack_to_dest_fp32_ok", lambda: False)
    assert not W.gres_eligible(x, w12, w3, r, g)

