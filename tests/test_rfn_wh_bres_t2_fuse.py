"""Card-free unit tests for Phase 1 design of `trimul_bres_t2_fuse` (WH 336 b4)."""

from __future__ import annotations

import ast
import importlib.util
import math
import pathlib

import torch

from tt_bio import bres_t2_fuse as F

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _parse_str_set_assignment(path: pathlib.Path, target_name: str) -> set[str]:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == target_name:
                    val = node.value
                    if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "frozenset":
                        arg = val.args[0]
                    else:
                        arg = val
                    if isinstance(arg, (ast.Tuple, ast.Set, ast.List)):
                        return {e.value for e in arg.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return set()


def test_lever_is_opt_in_only():
    name = "trimul_bres_t2_fuse"
    if importlib.util.find_spec("ttnn") is not None:
        from tt_bio import tenstorrent as T
        from tt_bio.rfd4 import trunk as R

        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name in R.TRAIN_DROPS
        assert name not in T.NORMAL_LEVERS
        assert name not in T.FAST_LEVERS
        assert name not in R.NORMAL_LEVERS
        assert name not in R.FAST_LEVERS
        assert name not in R.BH_NORMAL_LEVERS
        assert name not in R.BH_FAST_LEVERS
        assert name not in R.WH_NORMAL_LEVERS
        assert name not in R.WH_FAST_LEVERS
        return

    tt_path = ROOT / "tt_bio" / "tenstorrent.py"
    tr_path = ROOT / "tt_bio" / "rfd4" / "trunk.py"
    assert name in _parse_str_set_assignment(tt_path, "LEVERS")
    assert name in _parse_str_set_assignment(tt_path, "UNGRADED_LEVERS")
    assert name in _parse_str_set_assignment(tr_path, "TRAIN_DROPS")
    for s in ("NORMAL_LEVERS", "FAST_LEVERS"):
        assert name not in _parse_str_set_assignment(tt_path, s)
        assert name not in _parse_str_set_assignment(tr_path, s)
    for s in ("BH_NORMAL_LEVERS", "BH_FAST_LEVERS", "WH_NORMAL_LEVERS", "WH_FAST_LEVERS"):
        assert name not in _parse_str_set_assignment(tr_path, s)


def test_standalone_t2pk_cb_bytes_match_wh_t2_v3():
    # Cross-check against measured WH-T2-V3.md exact CB bytes at (kt=8, nt=12, Mb=4).
    v_h3, xcp_h3 = F.phase2_t2pk_cb_bytes(8, 12, 4, ln_batch=False, with_c0=True, with_c15=True, pk_in=2)
    assert v_h3 == 1_171_456 and xcp_h3 is True
    v_lnb, xcp_lnb = F.phase2_t2pk_cb_bytes(8, 12, 4, ln_batch=True, ln_fused=1, with_c0=True, with_c15=True, pk_in=2)
    assert v_lnb == 1_159_168 and xcp_lnb is True
    v_in1, _ = F.phase2_t2pk_cb_bytes(8, 12, 4, ln_batch=True, ln_fused=1, with_c0=True, with_c15=True, pk_in=1)
    assert v_in1 == 1_124_352
    v_in3, _ = F.phase2_t2pk_cb_bytes(8, 12, 4, ln_batch=False, with_c0=True, with_c15=True, pk_in=3)
    assert v_in3 == 1_206_272


def test_arch3_l1_budget_and_rejected_alternatives():
    # Architecture 3 (in-place retile, Mb=2, ln_batch=True, c_16 aliased onto c_4): FITS 0.85 cap.
    plan = F.plan_wh_fusion(s_tiles=11, c_x_tiles=8, c_z_tiles=12, ncores=72, mb=2, ln_batch=True)
    assert plan.x_buf_tiles_per_core == 2
    assert plan.x_buf_bytes == 557_056
    assert plan.wp_bytes == 196_608 >= plan.retile_scratch_bytes == 131_072
    assert plan.phase1_ta0_bytes == 868_224
    assert plan.phase1_ta1_bytes == 890_752
    assert plan.xc_p_alias is True
    assert plan.phase2_bytes == 1_063_936
    assert plan.fits_85 is True
    assert F.WH_L1_CAP_85 - plan.peak_bytes == 122_174

    # Mb=4 exceeds 0.85 cap alongside x_buf_2.
    plan_m4 = F.plan_wh_fusion(s_tiles=11, c_x_tiles=8, c_z_tiles=12, ncores=72, mb=4, ln_batch=True)
    assert plan_m4.fits_85 is False

    # Separate c_0 + c_15 copy exceeds 0.85 cap at Mb=2.
    sep_bytes, _ = F.phase2_t2pk_cb_bytes(
        8, 12, 2, x_buf_bytes=557_056, ln_batch=True, with_c0=True, with_c15=True, pk_in=2
    )
    assert sep_bytes > F.WH_L1_CAP_85

    # Architecture 2 (2D grid 8x9): ceil(11/8)*ceil(11/9)=4 spatial tiles on worst-case core.
    arch2_x_buf = math.ceil(11 / 8) * math.ceil(11 / 9) * 256 * F.BFP8_TILE_BYTES
    assert arch2_x_buf == 1_114_112
    assert F.WH_L1_CAP_85 - arch2_x_buf == 71_998  # cannot fit Phase 1 or Phase 2

    ok, why = F.eligible_shape(4, 352, 256, 384, ncores=72)
    assert ok and why == "ok"


def test_owner_map_and_work_steal_balance():
    owners = F.x_owner_map(11, 11, 72)
    assert len(owners) == 121
    assert len(set(owners.values())) == 121
    counts = [0] * 72
    for c, slot in owners.values():
        assert 0 <= slot < 2
        counts[c] += 1
    assert counts.count(2) == 49
    assert counts.count(1) == 23

    slices, balance = F.work_steal_plan(11, 11, 72, rows_per_tile=32)
    assert len(slices) == 72
    assert balance >= 0.995
    # Verify exact disjoint coverage of all 121 * 32 = 3,872 row-tiles.
    covered = set()
    for core_slices in slices:
        for i, j, r0, rc in core_slices:
            assert rc > 0
            for r in range(r0, r0 + rc):
                key = (i, j, r)
                assert key not in covered
                covered.add(key)
    assert len(covered) == 11 * 11 * 32


def test_dram_floor_matches_wh_ceiling2():
    d = F.dram_bytes_and_floor_ms(batch=4, s_tiles=11, c_x_tiles=8, c_z_tiles=12, calls_d3=42)
    assert round(d["x_call_mb"], 2) == 134.81
    assert round(d["z_call_mb"], 2) == 202.21
    assert round(d["unfused_ms"], 2) == 205.03
    assert round(d["fused_ms"], 2) == 154.98
    assert round(d["saved_ms"], 2) == 50.05
    assert round(d["saved_sd"], 3) == 0.751


def test_in_place_retile_and_fused_math_fp64_parity():
    torch.manual_seed(0)
    # 1 spatial tile (32x32 pairs) across C_x=256 channels, C_z=384 output channels.
    C_x, C_z, S = 256, 384, 32
    a = torch.randn(C_x, S, S, dtype=torch.float64)
    b = torch.randn(C_x, S, S, dtype=torch.float64)
    ln_w = torch.randn(C_x, dtype=torch.float64)
    wp = torch.randn(C_x, C_z, dtype=torch.float64)
    g = torch.randn(S, S, C_z, dtype=torch.float64)
    z_resid = torch.randn(S, S, C_z, dtype=torch.float64)
    eps = 1e-5

    # Channel-parallel bmm_res output x_cm [C_x, S, S].
    x_cm = torch.bmm(a, b)
    # In-place retile per 32-channel block: [32ch, 32i, 32j] -> [32i, 32j, 32ch].
    x_retiled = torch.empty(S, S, C_x, dtype=torch.float64)
    for ct in range(C_x // 32):
        blk = x_cm[ct * 32 : (ct + 1) * 32].clone()  # staged in c_1 (wp) scratch
        x_retiled[:, :, ct * 32 : (ct + 1) * 32] = blk.permute(1, 2, 0).contiguous()

    # Reference unfused path: permute directly, LN (no_gb folded gamma), linear_z, sigmoid gate, resid add.
    x_ref = x_cm.permute(1, 2, 0)
    def run_t2(x_in):
        mean = x_in.mean(dim=-1, keepdim=True)
        var = ((x_in - mean) ** 2).mean(dim=-1, keepdim=True)
        xn = (x_in - mean) * torch.rsqrt(var + eps)
        w_fold = ln_w[:, None] * wp
        return z_resid + torch.sigmoid(g) * (xn @ w_fold)

    assert torch.equal(x_retiled, x_ref)
    got = run_t2(x_retiled)
    ref = run_t2(x_ref.contiguous())
    assert torch.equal(got, ref)


def test_retile_staging_and_kernel_scaffold():
    from pathlib import Path

    plan = F.plan_wh_fusion()
    p2_non_x = plan.phase2_bytes - plan.x_buf_bytes
    rt_bytes = F.retile_phase_bytes(c_x_tiles=8)
    assert rt_bytes == 409_600
    assert rt_bytes <= p2_non_x
    assert p2_non_x - rt_bytes == 97_280

    ch = F.channel_partition(256, ncores=72)
    assert len(ch) == 72
    assert sum(cnt for _, cnt in ch) == 256
    assert max(cnt for _, cnt in ch) == 4
    assert min(cnt for _, cnt in ch) == 3

    p2_blks = F.build_phase2_blocks(mt=11, nt=11, ncores=72, mb=2)
    assert len(p2_blks) == 72
    assert sum(len(b) for b in p2_blks) == 11 * 11 * (32 // 2)

    kdir = Path(__file__).resolve().parent.parent / "tt_bio" / "kernels" / "bres_t2_fuse"
    for name in ("common.hpp", "reader.cpp", "writer.cpp", "compute.cpp"):
        p = kdir / name
        assert p.is_file() and p.stat().st_size > 1000


def test_pool_layout_and_runtime_args_abi():
    for ta in (False, True):
        pl = F.pool_layout_bytes(s_tiles=11, c_x_tiles=8, c_z_tiles=12, mb=2, transpose_a=ta)
        assert pl["p1_total"] <= pl["pool_size"]
        assert pl["rt_total"] <= pl["pool_size"]
        assert pl["p2_total"] <= pl["pool_size"]
        assert pl["pool_size"] % F.BFP8_TILE_BYTES == 0
        assert pl["pool_size"] % F.BF16_TILE_BYTES == 0
        assert pl["pool_size"] % F.FP32_TILE_BYTES == 0
        assert pl["xc_need"] <= pl["p2_p"]
        assert pl["total_l1"] <= F.WH_L1_CAP_85

    rt = F.build_core_runtime_args(s_tiles=11, c_x_tiles=8, ncores=72, mb=2)
    assert len(rt) == 72
    row_lens = {len(row) for row in rt}
    assert len(row_lens) == 1, f"variable runtime arg lengths: {row_lens}"
    target_len = next(iter(row_lens))
    covered_ch = set()
    covered_p2 = set()
    total_owned = 0
    for c, row in enumerate(rt):
        cid, ch0, ch_cnt, n_own, n_blk = row[:5]
        assert cid == c
        total_owned += n_own
        active_len = 5 + n_blk * 4
        assert active_len <= target_len
        assert all(v == 0 for v in row[active_len:])
        for ch in range(ch0, ch0 + ch_cnt):
            assert ch not in covered_ch
            covered_ch.add(ch)
        for bi in range(n_blk):
            si, sj, row0, slot = row[5 + bi * 4 : 5 + bi * 4 + 4]
            assert 0 <= si < 11 and 0 <= sj < 11 and 0 <= row0 < 32 and row0 % 2 == 0 and slot in (0, 1)
            key = (si, sj, row0)
            assert key not in covered_p2
            covered_p2.add(key)
    assert len(covered_ch) == 256
    assert total_owned == 11 * 11
    assert len(covered_p2) == 11 * 11 * (32 // 2)


def test_phase2_steal_plan_and_runtime_args_abi():
    p2_blks, steal_reads, bal = F.build_phase2_steal_plan(11, 11, ncores=72, mb=2)
    assert bal >= 0.995
    counts = [len(b) for b in p2_blks]
    assert max(counts) == 27 and min(counts) == 26
    owners = F.x_owner_map_chunked(1, 11, 11, 72)
    covered = set()
    for c, blks in enumerate(p2_blks):
        for si, sj, src_row0, raw_slot in blks:
            db = (raw_slot >> 8) & 0xFF
            slot = raw_slot & 0xFF
            dst_row0_p1 = (raw_slot >> 16) & 0xFF
            assert db == 0 and slot in (0, 1)
            key = (si, sj, src_row0)
            assert key not in covered
            covered.add(key)
            if dst_row0_p1:
                assert owners[(0, si, sj)] != (c, slot)
                assert 0 <= dst_row0_p1 - 1 <= 30 and (dst_row0_p1 - 1) % 2 == 0
            else:
                assert owners[(0, si, sj)] == (c, slot)
    assert len(covered) == 11 * 11 * 16

    # Verify every stolen block matches a steal_read targeting the donor's retiled slot 1.
    for c in range(72):
        stolen_blks = [b for b in p2_blks[c] if (b[3] >> 16) & 0xFF]
        assert len(stolen_blks) == len(steal_reads[c])
        dst_seen = set()
        for blk, (donor_c, src_row0, dst_row0) in zip(stolen_blks, steal_reads[c]):
            si, sj, b_src_row0, raw_slot = blk
            assert owners[(0, si, sj)] == (donor_c, 1)
            assert src_row0 == b_src_row0
            assert ((raw_slot >> 16) & 0xFF) == dst_row0 + 1
            assert dst_row0 not in dst_seen
            dst_seen.add(dst_row0)

    rt = F.build_core_runtime_args(11, 8, ncores=72, mb=2, b_chunk=1, p2_steal=True)
    assert len(rt) == 72
    lens = {len(r) for r in rt}
    assert len(lens) == 1
    steal_off = 5 + 4 * 27
    for c, row in enumerate(rt):
        assert row[0] == c
        assert row[steal_off] == len(steal_reads[c])
        active_end = steal_off + 1 + 3 * row[steal_off]
        assert all(v == 0 for v in row[active_end:])

    # Verify compile-time arg & define markers stay consistent with BH tests.
    kdir = pathlib.Path(__file__).resolve().parent.parent / "tt_bio" / "kernels" / "bres_t2_fuse"
    reader_src = (kdir / "reader.cpp").read_text()
    writer_src = (kdir / "writer.cpp").read_text()
    compute_src = (kdir / "compute.cpp").read_text()
    assert "TensorAccessorArgs<19>()" in reader_src
    assert "TensorAccessorArgs<14>()" in writer_src
    assert "BR_MCAST" in writer_src and "noc_semaphore_set_multicast" in writer_src
    assert "P2_STEAL" in reader_src and "P2_STEAL" in compute_src
    assert "dst_row0_p1" in compute_src


def test_compact_tz_unlocks_persist_w_on_wh_352():
    for ta in (False, True):
        pl_pw = F.pool_layout_bytes(11, 8, 12, mb=2, transpose_a=ta, ncores=72, b_chunk=1, persist_w=True)
        pl_no = F.pool_layout_bytes(11, 8, 12, mb=2, transpose_a=ta, ncores=72, b_chunk=1, persist_w=False)
        assert pl_no["rt_total"] == 409_600  # preserves BH test expectation when persist_w=False
        assert pl_pw["rt_total"] == 348_160
        assert pl_pw["pool_size"] == 348_160
        assert pl_pw["p1_total"] <= pl_pw["pool_size"]
        assert pl_pw["p2_total"] <= pl_pw["pool_size"]
        assert pl_pw["total_l1"] <= F.default_l1_cap_85(72)
    pl_ta1_pw = F.pool_layout_bytes(11, 8, 12, mb=2, transpose_a=True, ncores=72, b_chunk=1, persist_w=True)
    assert pl_ta1_pw["p1_total"] == 344_256
    assert pl_ta1_pw["total_l1"] == 1_149_024


