"""Which (q_chunk, k_chunk) pairs the fused triangle-attention kernel is offered above 1024
padded tokens, in what order, and that nothing at or below 1024 moves.

`triatt_sdpa.fused_pairs` is the only place that knows the fused kernel's two constraints pull in
opposite directions -- one q chunk per core against a persistent mask CB that grows with q_chunk
and not with k_chunk. A regression there does not fail loudly: the kernel declines, the stock op
serves, and the fold is 2-3x slower on this op with the identical output shape. So the invariants
are asserted rather than left to a perf run to notice.

Opens no device.
"""

import pytest

ttnn = pytest.importorskip("ttnn")

from tt_bio import sdpa_generic as SG                                       # noqa: E402
from tt_bio import triatt_sdpa as TS                                        # noqa: E402

CORES, HEADS, HEAD_DIM = 110, 4, 32


@pytest.fixture
def cap():
    """Set `_Q_SPLIT_MAX_S` and clear the memo around a case, both ways."""
    def _set(value):
        TS.fused_pairs.cache_clear()
        TS._Q_SPLIT_MAX_S = value
    before = TS._Q_SPLIT_MAX_S
    yield _set
    _set(before)


def test_the_above_cap_route_is_strictly_above_the_cap():
    """What keeps every length that folds today byte-identical. `_tri_att_sdpa_at` may consult
    `fused_pairs` only where the stock ladder serves the fused kernel nothing, and that boundary
    is the cap itself -- at and below it the ladder already lands on a fused pair."""
    import inspect

    from tt_bio import tenstorrent as T
    src = inspect.getsource(T._tri_att_fused_large_s)
    assert "q_len > _triatt_sdpa._Q_SPLIT_MAX_S" in src
    # Both entry points take the one route: the stock ladder and the HiFi one OpenFold3 ships.
    # The HiFi entry reaches it through `_tri_att_hifi_ladder`, at the native length and again at
    # each padded length the pad-up tries.
    assert "_tri_att_fused_large_s(" in inspect.getsource(T._tri_att_sdpa_at)
    assert "_tri_att_fused_large_s(" in inspect.getsource(T._tri_att_hifi_ladder)
    assert "_tri_att_hifi_ladder(" in inspect.getsource(T._tri_att_sdpa_hifi_inner)
    assert "_tri_att_hifi_ladder(" in inspect.getsource(T._tri_att_hifi_pad_up)
    # On since the shipped-config fold A/B priced it: 1.1856x on a 200-step 1536 aa fold, 15.3x
    # its own A/A floor. What keeps the flip safe is the line above, not this one -- at and below
    # the cap the route is unreachable, so every length that folds today is byte-identical.
    assert T._SDPA_FUSED_LARGE_S is True, "the above-cap route ships on"
    assert TS._Q_SPLIT_MAX_S == 1024, "the cap moved; the neutrality argument moved with it"


def test_fused_pairs_does_not_read_the_cap(cap):
    """`fused_pairs` enumerates uncapped on purpose -- the cap governs the STOCK ladder, and the
    above-cap route is the one caller allowed past it (`sdpa(..., q_split_cap=0)`). So its answer
    must not move with the cap, at any length."""
    for seq in (512, 768, 1024, 1536, 2208):
        cap(1024)
        shipped = TS.fused_pairs(seq, HEADS, HEAD_DIM, CORES, None)
        cap(4096)
        assert TS.fused_pairs(seq, HEADS, HEAD_DIM, CORES, None) == shipped, seq
        assert (seq <= 1024) or shipped, seq


def test_the_pick_is_the_cheapest_per_core_not_the_widest_k(cap):
    """Widest-k-first was right at padded 864, where every candidate lit up the same core count.
    Above 1024 it forces a q narrow enough to idle cores, and `per_core_cost` picks instead.

    The three numbers are measured interleaved against the incumbent ladder
    (`perf/ttx_a3/ab1536_qb2c2.json`, `perf/bgsdpa/ab1920.json`, `ab2208.json`): widest-k-first
    2.061x / 1.518x / 1.865x, these picks 2.737x / 2.678x / 1.865x, surface best
    2.862x / 2.678x / 1.865x."""
    cap(4096)
    assert TS.fused_pairs(1536, HEADS, HEAD_DIM, CORES, None)[0] == (256, 512)
    assert TS.fused_pairs(1920, HEADS, HEAD_DIM, CORES, None)[0] == (160, 960)
    assert TS.fused_pairs(2208, HEADS, HEAD_DIM, CORES, None)[0] == (96, 736)
    assert TS.fused_pairs(2592, HEADS, HEAD_DIM, CORES, None)[0] == (96, 864)
    # A 32-wide k rescales the accumulator seq/32 times, so it must never lead even though its
    # narrow CB lets a very wide q fit beside it.
    for seq in (1536, 1920, 2208, 2592):
        assert TS.fused_pairs(seq, HEADS, HEAD_DIM, CORES, None)[0][1] > 32, seq


def test_a_length_with_no_usable_divisor_offers_nothing(cap):
    """1856 = 2^6 * 29, so its 32-aligned divisors are 32, 64, 928 and 1856. 928 and 1856 blow
    the persistent mask CB; 64 and 32 leave 29 and 58 q chunks against the 27 a 110-core grid can
    give one each. Nothing fits, and an empty answer is a real answer."""
    cap(4096)
    assert SG.chunk_divisors(1856) == (1856, 928, 64, 32)
    assert TS.fused_pairs(1856, HEADS, HEAD_DIM, CORES, None) == ()


def test_every_offered_pair_divides_and_fits(cap):
    """The two things the kernel refuses on, checked against the model rather than the device."""
    cap(4096)
    for seq in (1152, 1536, 2208, 2304, 2592):
        for qc, kc in TS.fused_pairs(seq, HEADS, HEAD_DIM, CORES, None):
            assert seq % qc == 0 and seq % kc == 0, (seq, qc, kc)
            q_pf = TS.q_parallel_factor(seq, HEADS, qc, CORES, cap=0)
            p = SG.plan_for_shape(seq, HEADS, HEAD_DIM, qc, kc,
                                  split=(max(CORES // (HEADS * q_pf), 1), HEADS, q_pf))
            pers = p["k_num_chunks"] * p["Sq_chunk_t"] * p["Sk_chunk_t"]
            assert p["q_per_core"] == 1 and not p["use_padded_mask"], (seq, qc, kc)
            assert SG.cb_fits_l1(p, mask_cb_tiles=pers), (seq, qc, kc)


def test_chunk_divisors_are_tile_aligned_and_widest_first():
    assert SG.chunk_divisors(2208) == (2208, 736, 96, 32)
    assert SG.chunk_divisors(1024) == (1024, 512, 256, 128, 64, 32)
    for d in SG.chunk_divisors(2592):
        assert 2592 % d == 0 and d % 32 == 0


def test_env_int_refuses_a_value_it_cannot_parse(monkeypatch):
    from tt_bio.envflags import env_int
    monkeypatch.setenv("TT_BIO_X_INT", "2208")
    assert env_int("TT_BIO_X_INT", 1024) == 2208
    monkeypatch.setenv("TT_BIO_X_INT", "")
    assert env_int("TT_BIO_X_INT", 1024) == 1024
    monkeypatch.setenv("TT_BIO_X_INT", "1o24")
    with pytest.raises(ValueError):
        env_int("TT_BIO_X_INT", 1024)


def test_padded_pairs_at_736_lead_with_the_measured_best():
    """736 is 23 tiles, prime: no dividing pair, so the ladder offers the padded route. On a
    Wormhole 8x9 grid at Protenix-v2's 8 heads its first pick must be q256 k768, the whole row as
    one even k chunk, the fastest padded pair measured (17.39 ms against 20.01 at q256 k384 and
    20.10 at q192 k768, perf/spd_attn/opbench.py on .107 chip 8)."""
    assert TS.fused_pairs(736, 8, HEAD_DIM, 72) == ()
    pairs = TS.fused_pairs(736, 8, HEAD_DIM, 72, padded=True)
    assert pairs[:2] == ((256, 768), (256, 384))


def _clear_pair_memos():
    for f in (TS.fused_pairs, getattr(TS, "_fused_pairs", None),
              getattr(TS, "_ranked_pairs", None), getattr(TS, "_costed_pairs", None)):
        if f is not None and hasattr(f, "cache_clear"):
            f.cache_clear()


def test_the_token_dit_is_priced_at_its_own_batch(monkeypatch):
    """The token DiT's batch is its 5 samples, not the sequence. Priced at batch 5 on a Wormhole
    8x9 grid at 16 heads and head dim 64, the first padded pair is the q192 split that lights 64
    cores (0.532 ms against 0.693 ms for q384 k256, the seq-priced pick; perf/spd_ditsdpa/opbench.py
    on .107 chips 3 and 11). The default batch is still the sequence, so triangle attention's order
    is unchanged.

    Priced at Wormhole's own L1 (`sdpa_generic.cb_budget`) whatever card runs the test: on Blackhole's
    budget q384 k384 also fits and leads, on a Wormhole host it does not, and the test read the host."""
    monkeypatch.setattr(SG, "cb_budget", lambda wormhole=None: SG.WH_CB_BUDGET)
    _clear_pair_memos()
    try:
        assert TS.fused_pairs(736, 16, 64, 72, padded=True, batch=5)[0] == (192, 768)
        assert TS.fused_pairs(736, 16, 64, 72, padded=True)[0] == (384, 256)
    finally:
        _clear_pair_memos()
    assert TS.fused_pairs(736, 8, HEAD_DIM, 72, padded=True, batch=736) == \
        TS.fused_pairs(736, 8, HEAD_DIM, 72, padded=True)


@pytest.mark.parametrize("cores", (72, 110, 130))
@pytest.mark.parametrize("seq", (544, 608, 736, 928, 992, 1184))
def test_every_padded_pair_pads_fits_and_is_one_q_chunk_per_core(seq, cores):
    for qc, kc in TS.fused_pairs(seq, 8, HEAD_DIM, cores, padded=True):
        assert qc // SG.TILE in TS._PADDED_CHUNK_TILES
        assert kc // SG.TILE in TS._PADDED_CHUNK_TILES or kc == TS._one_k_chunk(seq)
        q_pf = TS.q_parallel_factor(seq, 8, qc, cores, cap=0)
        p = SG.plan_for_shape(seq, 8, HEAD_DIM, qc, kc, grid=(cores, 1),
                              split=(max(cores // (8 * q_pf), 1), 8, q_pf))
        assert p["use_padded_mask"] and p["q_per_core"] == 1 and p["nh_per_core"] == 1
        assert SG.cb_fits_l1(p, mask_cb_tiles=p["k_num_chunks"] * p["Sq_chunk_t"] * p["Sk_chunk_t"])


def test_the_padded_route_is_offered_once_and_only_before_a_stock_rung():
    """A length served fused today must never reach the padded route: it is called from the
    ladder's `padded()` closure, which every stock rung and the gated exit go through first."""
    import inspect

    from tt_bio import tenstorrent as T
    src = inspect.getsource(T._tri_att_sdpa_at)
    assert src.count("_tri_att_fused_padded(") == 1
    assert src.count("o = padded()") == 2
    first_stock = src.index("fused_sdpa(")
    assert src.index("o = padded()") < first_stock


@pytest.mark.parametrize("cores", (64, 72, 110, 130))
@pytest.mark.parametrize("seq", (288, 544, 576, 608, 736, 800, 928, 1184))
def test_triatt_q10_keeps_the_k_chunk_and_offers_q320_at_608(seq, cores):
    import tt_bio.tenstorrent as T
    _clear_pair_memos()
    try:
        for heads in (4, 8, 12, 16):
            off = TS.fused_pairs(seq, heads, HEAD_DIM, cores, padded=True)
            with T.levers({"triatt_q10"}):
                on = TS.fused_pairs(seq, heads, HEAD_DIM, cores, padded=True)
            assert set(off) <= set(on) and (not off or on[0][1] == off[0][1])
        if (seq, cores) == (608, 72):
            assert TS.fused_pairs(608, 12, HEAD_DIM, 72, padded=True)[0] == (256, 640)
            with T.levers({"triatt_q10"}):
                assert TS.fused_pairs(608, 12, HEAD_DIM, 72, padded=True)[0] == (320, 640)
    finally:
        _clear_pair_memos()
