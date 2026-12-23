"""`bmm_res.cb_bytes` prices the circular buffers `trimul_bres` plans, so an L1 neighbour can be decided up front.

On a Wormhole Galaxy chip at 512 aa the trimul's L1 `a` operand (TT_BIO_OF3L1_TMA) was refused by the device once
per trimul direction and process, because the gate reserved 640 KiB per core and bres plans ~1.2 MB. The two
refusals quote the CB region's end (.103, OpenFold3 --fast 512, spd-galaxy of3hang 10-18); both sit one fixed base
above `cb_bytes`, and `a` was allocated at 1032192.

Run: python3 -m pytest tests/test_bmm_res_cb_bytes.py   (needs ttnn importable, no device)
"""
import ttnn

from tt_bio import bmm_res, tenstorrent

WH_L1 = 1499136                  # the refusal's L1 size
WH_BANK = 1395424                # unreserved bytes per core on a Wormhole 8x9 grid
WH_BASE = WH_L1 - WH_BANK
A_AT = 1032192                   # where the L1 `a` [1, 64, 512, 512] bf16 landed, 72 cores


def test_cb_bytes_reproduce_the_devices_refusals():
    b16 = ttnn.bfloat16
    assert WH_BASE + bmm_res.cb_bytes(16, 16, b16, b16, False) == 1283360
    assert WH_BASE + bmm_res.cb_bytes(16, 16, b16, b16, True) == 1316128


def test_a_operand_cannot_sit_beside_bres_at_512():
    a_per_core = WH_L1 - A_AT
    assert a_per_core * 72 >= 64 * 512 * 512 * 2
    assert a_per_core > WH_BANK - bmm_res.cb_bytes(16, 16, ttnn.bfloat16, ttnn.bfloat16, True)


def test_declines_without_fp32_dest():
    ckc = ttnn.WormholeComputeKernelConfig(fp32_dest_acc_en=False)
    assert bmm_res.cb_bytes(16, 16, ttnn.bfloat16, ttnn.bfloat16, False, ckc) == 0


def test_split_plans_two_column_blocks_at_1024_and_leaves_512_alone():
    t = bmm_res.MG.tile_bytes(ttnn.bfloat16)
    for ta in (False, True):
        assert bmm_res._plan(32, 32, t, t, transpose_a=ta, split=False) == (0, 0)
        assert bmm_res._plan(32, 32, t, t, transpose_a=ta, split=True) == (2, 1)
        assert bmm_res._plan(24, 24, t, t, transpose_a=ta, split=True) == (2, 1)
        assert bmm_res._plan(16, 16, t, t, transpose_a=ta, split=True) == bmm_res._plan(16, 16, t, t, transpose_a=ta,
                                                                                          split=False)
    assert bmm_res._plan(30, 30, t, t, transpose_a=True, split=True) == (2, 1)   # 960: NB 15, drained a tile at a time


def test_split_defaults_to_wormhole_only(monkeypatch):
    t = bmm_res.MG.tile_bytes(ttnn.bfloat16)
    monkeypatch.setattr(bmm_res, "BRES_SPLIT", None)
    for arch, want in (("wormhole_b0", (2, 1)), ("blackhole", (0, 0))):
        monkeypatch.setattr(tenstorrent, "arch_name", lambda: arch)
        assert bmm_res._plan(32, 32, t, t, transpose_a=True) == want
    monkeypatch.setattr(bmm_res, "BRES_SPLIT", True)
    assert bmm_res._plan(32, 32, t, t, transpose_a=True) == (2, 1)


def test_plan_res_a_fits_512_l1_and_falls_back_cleanly():
    b16 = bmm_res.MG.tile_bytes(ttnn.bfloat16)
    b8 = bmm_res.MG.tile_bytes(ttnn.bfloat8_b)
    # Outgoing (TA=0): 256*2048 + 32*2048 + 8*1088 = 598528 <= 602496
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, False, 602496) == (2, 1, 0, 598528, 16)
    # Incoming (TA=1): out_depth=1, a_raw=4 (602368) fits 602496; tight 600000 steps down to a_raw=2 (598272)
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, True, 602496, ag_raw=2) == (1, 2, 4, 602368, 16)
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, True, 600000, ag_raw=2) == (1, 2, 2, 598272, 16)
    # Below minimum (e.g. 110-core p300c ~527 KB free): declines cleanly (None) so caller falls back to ns=2
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, False, 527000) is None
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, True, 527000) is None


def test_tail_split_res_a_steps_down_across_bh_grids():
    # Galaxy BH 120 cores: rem=8, 8*8=64 <= 120 -> (2, 4)
    assert bmm_res._tail_split_res_a(128, 120, 16, 16, 4, 2, 4) == (2, 4)
    # p300c 110 cores: rem=18, 18*8=144 > 110 -> steps down to 18*4=72 <= 110
    tm, tn = bmm_res._tail_split_res_a(128, 110, 16, 16, 4, 2, 4)
    assert tm * tn == 4 and 18 * tm * tn <= 110
    # p150a 130 cores: C < avail -> no tail wave
    assert bmm_res._tail_split_res_a(128, 130, 16, 16, 4, 2, 4) == (1, 1)


def test_plan_whole_ch_fits_small_shapes_and_declines_512():
    b8 = bmm_res.MG.tile_bytes(ttnn.bfloat8_b)
    b16 = bmm_res.MG.tile_bytes(ttnn.bfloat16)
    # 128 tokens (4x4, 16 tiles/ch): K=4 fits easily for both TA=0 and TA=1
    k, kw, tot = bmm_res._plan_whole_ch(4, 4, 4, b8, b8, b8, False, k_cap=4)
    assert (k, kw) == (4, 4) and tot <= bmm_res.L1_BUDGET
    k, kw, tot = bmm_res._plan_whole_ch(4, 4, 4, b8, b8, b8, True, k_cap=4)
    assert (k, kw) == (4, 4) and tot <= bmm_res.L1_BUDGET
    # 256 tokens (8x8, 64 tiles/ch): K=2 fits for both TA=0 and TA=1 in 1200 KB
    k, kw, tot = bmm_res._plan_whole_ch(8, 8, 8, b8, b8, b8, False, k_cap=4)
    assert (k, kw) == (2, 2) and tot <= bmm_res.L1_BUDGET
    k, kw, tot = bmm_res._plan_whole_ch(8, 8, 8, b8, b8, b8, True, k_cap=4)
    assert (k, kw) == (2, 2) and tot <= bmm_res.L1_BUDGET
    # 256 tokens bf16: steps down to K=1 cleanly
    k, kw, tot = bmm_res._plan_whole_ch(8, 8, 8, b16, b16, b16, True, k_cap=4)
    assert (k, kw) == (1, 1) and tot <= bmm_res.L1_BUDGET
    # 512 tokens (16x16, 256 tiles/ch > 64): declines cleanly so standard / res_a serves
    assert bmm_res._plan_whole_ch(16, 16, 16, b8, b8, b8, False) is None


def test_bh_dram_lever_is_bh_default_and_plans_fit(monkeypatch):
    from types import SimpleNamespace
    from tt_bio.rfd4 import trunk as R

    monkeypatch.setattr(tenstorrent, "arch_name", lambda: "blackhole")

    assert "trimul_bres_bh_dram" in tenstorrent.LEVERS
    assert "trimul_bres_bh_dram" in tenstorrent.UNGRADED_LEVERS
    assert "trimul_bres_bh_dram" in R.TRAIN_DROPS
    assert "trimul_bres_bh_dram" in R.BH_NORMAL_LEVERS
    assert "trimul_bres_bh_dram" in R.BH_FAST_LEVERS
    for s in (tenstorrent.NORMAL_LEVERS, tenstorrent.FAST_LEVERS,
              R.NORMAL_LEVERS, R.FAST_LEVERS,
              R.WH_NORMAL_LEVERS, R.WH_FAST_LEVERS):
        assert "trimul_bres_bh_dram" not in s

    # Module-level DRAM switches default off / neutral.
    assert bmm_res.FORCE_RES_A is False
    assert bmm_res.DRAM_TAIL_SPLIT == 1
    assert bmm_res.ROW_ROT is False
    assert bmm_res.A_BULK is False
    assert bmm_res.DRAM_B_PACE == 0

    b8 = bmm_res.MG.tile_bytes(ttnn.bfloat8_b)
    for ta in (False, True):
        assert bmm_res._plan(16, 16, b8, b8, out_bytes=b8, transpose_a=ta, a_depth=16, split=False) == (1, 2)
        for bd in (2, 4, 8, 16):
            plan = bmm_res._plan_res_a(16, 16, b8, b8, b8, ta, bmm_res.L1_BUDGET, b_depth=bd)
            assert plan is not None and plan[3] <= bmm_res.L1_BUDGET

    mk = lambda shape, dt=ttnn.bfloat8_b: SimpleNamespace(shape=shape, dtype=dt)
    kw_out = bmm_res.dram_kwargs(mk((4, 256, 512, 512)), mk((4, 256, 512, 512)), False, True)
    kw_in = bmm_res.dram_kwargs(mk((4, 256, 512, 512)), mk((4, 256, 512, 512)), True, False)
    assert kw_out["b_split_cols"] == 6 and kw_out["tail_split"] == 2 and kw_out["b_pace"] == 16
    assert kw_out["b_ovlp"] is True and kw_out["b0_ovlp"] is True and kw_out["m2n2"] is True
    assert kw_in["b_split_cols"] == 8 and kw_in["tail_split"] == 3 and kw_in["a_depth"] == 16 and kw_in["a_bulk"] is True
    assert kw_in["ta_rows"] == 8 and kw_in["out_depth"] == 4 and kw_in["out_batch"] is True
    assert kw_in["b_pace"] == 32 and kw_in["a_pace"] == 64
    assert kw_in["b_ovlp"] is True and kw_in["m2n2"] is True and kw_in["a_first"] is True and kw_in["defer_bwait"] is True
    b16 = bmm_res.MG.tile_bytes(ttnn.bfloat16)
    for ta, kw in ((False, kw_out), (True, kw_in)):
        tr = kw.get("ta_rows", 2 if kw.get("m2n2") else 1) if ta else 0
        od = kw.get("out_depth", 2)
        need = (2 * 16 * 16 * b8 + kw["a_depth"] * 16 * b8 + tr * 16 * b16 + od * 16 * b8)
        assert need <= bmm_res.L1_BUDGET
    for other in (mk((32, 256, 256, 256)), mk((128, 256, 128, 128)), mk((4, 256, 512, 512), ttnn.bfloat16)):
        assert bmm_res.dram_kwargs(other, other) == {"tail_split": 1, "res_a": False}


def test_b_split_v2_l1_plans_fit_1200kb():
    b8 = bmm_res.MG.tile_bytes(ttnn.bfloat8_b)
    b16 = bmm_res.MG.tile_bytes(ttnn.bfloat16)
    # Candidate v2 configs for 512 b4: all must fit L1_BUDGET (1200 KiB = 1,228,800 B).
    for nb0, ad, tr, ta in (
        (4, 2, 2, False),
        (4, 8, 2, False),
        (4, 32, 2, False),
        (6, 2, 2, False),
        (8, 32, 2, True),
        (8, 16, 4, True),
        (8, 16, 8, True),
    ):
        need = 2 * 16 * 16 * b8 + ad * 16 * b8 + (tr * 16 * b16 if ta else 0) + 2 * 16 * b8
        assert need <= bmm_res.L1_BUDGET, (nb0, ad, tr, ta, need)


def test_b_split_v3_out_batch_and_a_first_guard(monkeypatch):
    from types import SimpleNamespace

    b8 = bmm_res.MG.tile_bytes(ttnn.bfloat8_b)
    b16 = bmm_res.MG.tile_bytes(ttnn.bfloat16)
    # v3 double-buffered cb_a + out_depth=4 (out_batch) L1 fit for 512 b4.
    for ad, od, tr, ta in (
        (4, 4, 2, False),
        (8, 4, 2, False),
        (16, 4, 8, True),
    ):
        need = 2 * 16 * 16 * b8 + ad * 16 * b8 + (tr * 16 * b16 if ta else 0) + od * 16 * b8
        assert need <= bmm_res.L1_BUDGET, (ad, od, tr, ta, need)

    mc = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    mk_t = lambda: SimpleNamespace(
        dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shape=(4, 256, 512, 512),
        padded_shape=(4, 256, 512, 512), memory_config=lambda: mc,
    )
    a, b = mk_t(), mk_t()
    monkeypatch.setattr(bmm_res._ops(), "declines_under_tape", lambda *args, **kw: False)
    # a_first without a_bulk deadlocks reader_bs vs compute_bs: must decline cleanly.
    assert bmm_res.matmul(a, b, b_split_cols=6, a_depth=2, a_first=True, defer_bwait=True,
                          b_ovlp=True, m2n2=True, out_dtype=ttnn.bfloat8_b) is None
    # out_batch without out_depth >= 4 (or without m2n2) must decline cleanly.
    assert bmm_res.matmul(a, b, b_split_cols=6, a_depth=4, out_depth=2, out_batch=True,
                          m2n2=True, out_dtype=ttnn.bfloat8_b) is None
    assert bmm_res.matmul(a, b, b_split_cols=6, a_depth=4, out_depth=4, out_batch=True,
                          m2n2=False, out_dtype=ttnn.bfloat8_b) is None


def test_b_split_v4_tail_split3_and_a_half_b0_guards(monkeypatch):
    from types import SimpleNamespace

    # Even-row 3-way tail partition for 512 b4 (mt=16, m2n2=True -> 6+6+4 = 16).
    slices = [bmm_res._tail_slice(16, 3, p, m2n2=True) for p in range(3)]
    assert slices == [(0, 6), (6, 6), (12, 4)]
    assert sum(rc for _, rc in slices) == 16
    assert all(rc % 2 == 0 for _, rc in slices)
    # 2-way and 4-way match the original equal-row split.
    assert [bmm_res._tail_slice(16, 2, p, m2n2=True) for p in range(2)] == [(0, 8), (8, 8)]
    assert [bmm_res._tail_slice(16, 4, p, m2n2=True) for p in range(4)] == [(0, 4), (4, 4), (8, 4), (12, 4)]
    # Non-m2n2 3-way partition.
    assert [bmm_res._tail_slice(16, 3, p, m2n2=False) for p in range(3)] == [(0, 6), (6, 5), (11, 5)]

    mc = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    mk_t = lambda: SimpleNamespace(
        dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shape=(4, 256, 512, 512),
        padded_shape=(4, 256, 512, 512), memory_config=lambda: mc,
    )
    a, b = mk_t(), mk_t()
    monkeypatch.setattr(bmm_res._ops(), "declines_under_tape", lambda *args, **kw: False)
    # a_half_b0 requires transpose_a, a_bulk (a_depth >= mt), and not b0_ovlp.
    assert bmm_res.matmul(a, b, b_split_cols=8, a_depth=16, a_bulk=True, transpose_a=False,
                          a_half_b0=True, ta_rows=8, m2n2=True, out_dtype=ttnn.bfloat8_b) is None
    assert bmm_res.matmul(a, b, b_split_cols=8, a_depth=8, a_bulk=True, transpose_a=True,
                          a_half_b0=True, ta_rows=8, m2n2=True, out_dtype=ttnn.bfloat8_b) is None
    assert bmm_res.matmul(a, b, b_split_cols=8, a_depth=16, a_bulk=True, transpose_a=True,
                          a_half_b0=True, b0_ovlp=True, ta_rows=8, m2n2=True, out_dtype=ttnn.bfloat8_b) is None


def test_auto_ta_rb_picks_verified_wh_bfp8_configs():
    b8 = bmm_res.MG.tile_bytes(ttnn.bfloat8_b)
    # 512: ns=1, depth=2 -> rb=8, ri=False, ad=2
    assert bmm_res._auto_ta_rb(16, 16, 16, 1, 2, b8, b8, b8, bmm_res.L1_BUDGET, 0) == (8, False, 2)
    # 768: ns=1, depth=1 -> rb=4, ri=True, ad=1
    assert bmm_res._auto_ta_rb(24, 24, 24, 1, 1, b8, b8, b8, bmm_res.L1_BUDGET, 0) == (4, True, 1)
    # 1280: ns=2, depth=1, ta_ag=40 -> rb=2, ri=True, ad=1
    assert bmm_res._auto_ta_rb(40, 40, 20, 2, 1, b8, b8, b8, bmm_res.L1_BUDGET, 40) == (2, True, 1)
    # Tight budget declines cleanly
    assert bmm_res._auto_ta_rb(16, 16, 16, 1, 2, b8, b8, b8, 650 * 1024, 0) == (1, False, None)


def test_wh_dram_lever_is_wh_default_and_odd_tail_slice_balances(monkeypatch):
    from types import SimpleNamespace
    from tt_bio.rfd4 import trunk as R

    monkeypatch.setattr(tenstorrent, "arch_name", lambda: "wormhole_b0")

    assert "trimul_bres_wh_dram" in tenstorrent.LEVERS
    assert "trimul_bres_wh_dram" in tenstorrent.UNGRADED_LEVERS
    assert "trimul_bres_wh_dram" in R.TRAIN_DROPS
    for s in (tenstorrent.NORMAL_LEVERS, tenstorrent.FAST_LEVERS,
              R.NORMAL_LEVERS, R.FAST_LEVERS,
              R.BH_NORMAL_LEVERS, R.BH_FAST_LEVERS):
        assert "trimul_bres_wh_dram" not in s
    for s in (R.WH_NORMAL_LEVERS, R.WH_FAST_LEVERS):
        assert "trimul_bres_wh_dram" in s

    # Odd mt=11 (352 tokens) tail splits stay balanced under both m2n2=False and m2n2=True.
    assert [bmm_res._tail_slice(11, 4, p, m2n2=True) for p in range(4)] == [(0, 3), (3, 3), (6, 3), (9, 2)]
    assert [bmm_res._tail_slice(11, 3, p, m2n2=True) for p in range(3)] == [(0, 4), (4, 4), (8, 3)]
    assert [bmm_res._tail_slice(11, 2, p, m2n2=True) for p in range(2)] == [(0, 6), (6, 5)]

    mc = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    mk_t = lambda: SimpleNamespace(
        dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shape=(4, 256, 352, 352),
        padded_shape=(4, 256, 352, 352), memory_config=lambda: mc,
    )
    a, b = mk_t(), mk_t()
    # Odd nb0 with m2n2 splits a 2-column subblock across cb_b0/cb_b1: must decline cleanly.
    assert bmm_res.matmul(a, b, b_split_cols=5, a_depth=2, m2n2=True, out_dtype=ttnn.bfloat8_b) is None
    # CB footprint check for largest WH 336 b4 candidate fits both 1200 KiB and WH bank.
    b8, b16 = bmm_res.MG.tile_bytes(ttnn.bfloat8_b), bmm_res.MG.tile_bytes(ttnn.bfloat16)
    need = 3 * 11 * 11 * b8 + 11 * 11 * b8 + 11 * 11 * b16 + 4 * 11 * b8
    assert need <= bmm_res.L1_BUDGET and need <= WH_BANK
    # On wormhole_b0, dram_kwargs reads WH_DRAM_CFG for 352 b1 (s1_bmm_352_b1) and 352 b4.
    mk_b1 = SimpleNamespace(
        dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shape=(1, 256, 352, 352),
        padded_shape=(1, 256, 352, 352), memory_config=lambda: mc,
    )
    kw_b1_out = bmm_res.dram_kwargs(mk_b1, mk_b1, False, True)
    kw_b1_in = bmm_res.dram_kwargs(mk_b1, mk_b1, True, False)
    assert kw_b1_out["tail_split"] == 1 and kw_b1_out["a_depth"] == 2 and kw_b1_out["b_pace"] == 4
    assert kw_b1_in["b_split_cols"] == 8 and kw_b1_in["tail_split"] == 1 and kw_b1_in["a_depth"] == 2
    assert kw_b1_in["b_ovlp"] is True and kw_b1_in["b0_ovlp"] is True and kw_b1_in["b_pace"] == 4
    # On wormhole_b0, dram_kwargs reads WH_DRAM_CFG for 352 b4 and leaves BH 512 b4 untouched.
    kw_out = bmm_res.dram_kwargs(mk_t(), mk_t(), False, True)
    kw_in = bmm_res.dram_kwargs(mk_t(), mk_t(), True, False)
    assert kw_out["b_split_cols"] == 9 and kw_out["tail_split"] == 4 and kw_out["a_depth"] == 11
    assert kw_out["a_bulk"] is True and kw_out["b_ovlp"] is True and kw_out["b0_ovlp"] is True
    assert kw_out["b_pace"] == 10 and kw_out["a_pace"] == 16
    assert kw_in["b_split_cols"] == 7 and kw_in["tail_split"] == 4 and kw_in["a_depth"] == 2
    assert kw_in["b_ovlp"] is True and kw_in["b0_ovlp"] is True and kw_in["b_pace"] == 4
    for ta, kw in ((False, kw_out), (True, kw_in)):
        need_cfg = 2 * 11 * 11 * b8 + kw["a_depth"] * 11 * b8 + (1 * 11 * b16 if ta else 0) + 2 * 11 * b8
        assert need_cfg <= bmm_res.L1_BUDGET and need_cfg <= WH_BANK
    # On wormhole_b0, dram_kwargs reads WH_DRAM_CFG for 352 b8 (p16_bmm_c28).
    mk_b8 = SimpleNamespace(
        dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shape=(8, 256, 352, 352),
        padded_shape=(8, 256, 352, 352), memory_config=lambda: mc,
    )
    kw_b8_out = bmm_res.dram_kwargs(mk_b8, mk_b8, False, True)
    kw_b8_in = bmm_res.dram_kwargs(mk_b8, mk_b8, True, False)
    assert kw_b8_out["b_split_cols"] == 8 and kw_b8_out["tail_split"] == 4 and kw_b8_out["a_depth"] == 11
    assert kw_b8_out["a_bulk"] is True and kw_b8_out["b_ovlp"] is True and kw_b8_out["b0_ovlp"] is True
    assert kw_b8_out["b_pace"] == 8 and kw_b8_out["a_pace"] == 16
    assert kw_b8_in["b_split_cols"] == 7 and kw_b8_in["tail_split"] == 4 and kw_b8_in["a_depth"] == 2
    assert kw_b8_in["b_ovlp"] is True and kw_b8_in["b0_ovlp"] is True and kw_b8_in["b_pace"] == 4
    mk_512 = SimpleNamespace(
        dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shape=(4, 256, 512, 512),
        padded_shape=(4, 256, 512, 512), memory_config=lambda: mc,
    )
    assert bmm_res.dram_kwargs(mk_512, mk_512, False, True) == {"tail_split": 1, "res_a": False}

    # Wide WH bf16 shapes (320/448/512): bfp8 out enables b8_ad2 for tri_in and ts4+od4 for tri_out.
    for C in (320, 448, 512):
        mk_w = SimpleNamespace(
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, shape=(1, C, 512, 512),
            padded_shape=(1, C, 512, 512), memory_config=lambda: mc,
        )
        kw_in_b8 = bmm_res.dram_kwargs(mk_w, mk_w, True, False, out_dtype=ttnn.bfloat8_b)
        kw_out_b8 = bmm_res.dram_kwargs(mk_w, mk_w, False, True, out_dtype=ttnn.bfloat8_b)
        kw_in_b16 = bmm_res.dram_kwargs(mk_w, mk_w, True, False, out_dtype=ttnn.bfloat16)
        kw_out_b16 = bmm_res.dram_kwargs(mk_w, mk_w, False, True, out_dtype=ttnn.bfloat16)
        assert kw_in_b8["b_split_cols"] == 8 and kw_in_b8["tail_split"] == 8 and kw_in_b8["a_depth"] == 2
        assert kw_in_b8["m2n2"] is True and kw_in_b8["b_ovlp"] is True and kw_in_b8["b0_ovlp"] is True
        assert kw_out_b8["b_split_cols"] == 8 and kw_out_b8["tail_split"] == 4 and kw_out_b8["out_depth"] == 4
        assert kw_in_b16 == {"tail_split": 1, "res_a": False}
        assert kw_out_b16["b_split_cols"] == 8 and kw_out_b16["tail_split"] == 8 and "out_depth" not in kw_out_b16
        b8_sz = bmm_res.MG.tile_bytes(ttnn.bfloat8_b)
        b16_sz = bmm_res.MG.tile_bytes(ttnn.bfloat16)
        need_in = 2 * 16 * 16 * b16_sz + 2 * 16 * b16_sz + 2 * 16 * b16_sz + 2 * 16 * b8_sz
        need_out = 2 * 16 * 16 * b16_sz + 2 * 16 * b16_sz + 4 * 16 * b8_sz
        assert need_in <= bmm_res.L1_BUDGET and need_in <= WH_BANK
        assert need_out <= bmm_res.L1_BUDGET and need_out <= WH_BANK

    # WH 1280 b1 ([1, 256, 1280, 1280], mt=40): bit-exact a-mcast and fallback configs for bfp8 and bf16.
    ts16 = [bmm_res._tail_slice(40, 16, p) for p in range(16)]
    assert sum(rc for _, rc in ts16) == 40 and all(rc in (2, 3) for _, rc in ts16)
    mk_1280_b8 = SimpleNamespace(
        dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shape=(1, 256, 1280, 1280),
        padded_shape=(1, 256, 1280, 1280), memory_config=lambda: mc,
    )
    mk_1280_b16 = SimpleNamespace(
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, shape=(1, 256, 1280, 1280),
        padded_shape=(1, 256, 1280, 1280), memory_config=lambda: mc,
    )
    assert bmm_res.dram_kwargs(mk_1280_b8, mk_1280_b8, False, True, out_dtype=ttnn.bfloat8_b) == {
        "tail_split": 1, "res_a": False, "a_mcast": True, "split": 8, "depth": 2,
        "a_depth": 8, "b_pace": 0, "og_rem": True,
    }
    for od in (None, ttnn.bfloat16):
        assert bmm_res.dram_kwargs(mk_1280_b8, mk_1280_b8, False, True, out_dtype=od) == {
            "tail_split": 1, "res_a": False, "a_mcast": True, "split": 4, "depth": 2,
            "a_depth": 4, "b_pace": 16, "read_rot": False,
        }
        assert bmm_res.dram_kwargs(mk_1280_b8, mk_1280_b8, True, False, out_dtype=od) == {
            "tail_split": 1, "res_a": False, "a_mcast": True, "split": 4, "depth": 2,
            "ta_ag": 40, "a_depth": 4, "b_pace": 0,
        }
    assert bmm_res.dram_kwargs(mk_1280_b8, mk_1280_b8, True, False, out_dtype=ttnn.bfloat8_b) == {
        "tail_split": 1, "res_a": False, "a_mcast": True, "split": 4, "depth": 2,
        "ta_ag": 40, "a_depth": 2, "b_pace": 0,
    }
    assert bmm_res.dram_kwargs(mk_1280_b8, mk_1280_b8, False, False) == {
        "tail_split": 8, "res_a": False,
    }
    assert bmm_res.dram_kwargs(mk_1280_b16, mk_1280_b16, False, True) == {
        "tail_split": 1, "res_a": False, "a_mcast": True, "split": 4, "depth": 1,
        "a_depth": 4, "b_pace": 0, "og_rem": True,
    }
    assert bmm_res.dram_kwargs(mk_1280_b16, mk_1280_b16, True, False) == {
        "tail_split": 1, "res_a": False, "a_mcast": True, "a_depth": 16, "b_pace": 16,
    }
    assert bmm_res.dram_kwargs(mk_1280_b16, mk_1280_b16, True, True) == {
        "tail_split": 1, "res_a": False,
    }


