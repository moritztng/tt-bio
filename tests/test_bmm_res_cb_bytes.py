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
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, False, 602496) == (2, 1, 0, 598528)
    # Incoming (TA=1): out_depth=1, a_raw=4 (602368) fits 602496; tight 600000 steps down to a_raw=2 (598272)
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, True, 602496, ag_raw=2) == (1, 2, 4, 602368)
    assert bmm_res._plan_res_a(16, 16, b16, b16, b8, True, 600000, ag_raw=2) == (1, 2, 2, 598272)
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

