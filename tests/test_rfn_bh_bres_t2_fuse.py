"""Card-free Phase 1 verification for Blackhole p300c Architecture 3 fusion (``bres_t2_fuse``)."""

from __future__ import annotations

import ast
import pathlib

import pytest

from tt_bio import bres_t2_fuse as f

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


def test_bh_constants_and_opt_in_only() -> None:
    assert f.BH_GRID == (11, 10)
    assert f.BH_NCORES == 110
    assert f.BH_L1_CAP_85 == 1_242_496
    assert f.default_l1_cap_85(f.BH_NCORES) == f.BH_L1_CAP_85
    assert f.default_l1_cap_85(f.WH_NCORES) == f.WH_L1_CAP_85

    tt_path = ROOT / "tt_bio" / "tenstorrent.py"
    assert "trimul_bres_t2_fuse" in _parse_str_set_assignment(tt_path, "LEVERS")
    assert "trimul_bres_t2_fuse" in _parse_str_set_assignment(tt_path, "UNGRADED_LEVERS")
    for name in ("NORMAL_LEVERS", "FAST_LEVERS", "BH_MODEL_LEVERS", "WH_MODEL_LEVERS"):
        assert "trimul_bres_t2_fuse" not in _parse_str_set_assignment(tt_path, name), (
            f"trimul_bres_t2_fuse leaked into {name}"
        )


@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("mb,expected", [(2, 813_152), (4, 1_169_504)])
def test_bh_256_b32_l1_budget(ta: bool, mb: int, expected: int) -> None:
    pl = f.pool_layout_bytes(8, 8, 12, mb=mb, transpose_a=ta, ncores=f.BH_NCORES, b_chunk=1)
    assert pl["total_l1"] == expected
    assert pl["pool_size"] % f.BFP8_TILE_BYTES == 0
    assert pl["pool_size"] % f.BF16_TILE_BYTES == 0
    assert pl["pool_size"] % f.FP32_TILE_BYTES == 0
    assert pl["total_l1"] <= f.BH_L1_CAP_85
    assert pl["xc_need"] <= pl["p2_p"]
    ok, reason = f.eligible_shape(32, 256, 256, 384, ncores=f.BH_NCORES, mb=mb)
    assert ok and reason == "ok"


def test_bh_256_b32_bchunk2_fits() -> None:
    pl = f.pool_layout_bytes(8, 8, 12, mb=2, transpose_a=False, ncores=f.BH_NCORES, b_chunk=2)
    assert pl["x_buf"] == 2 * 8 * 32 * f.BFP8_TILE_BYTES
    assert pl["total_l1"] == 1_091_680
    assert pl["total_l1"] <= f.BH_L1_CAP_85


def test_bh_chunked_owner_map_and_default_bchunk() -> None:
    assert f.default_b_chunk(128, 4, 8, 12, mb=2, ncores=f.BH_NCORES) == 13
    assert f.default_b_chunk(32, 8, 8, 12, mb=2, ncores=f.BH_NCORES) == 3
    for st, bc in ((4, 13), (4, 8), (8, 3), (8, 2)):
        rt = f.build_core_runtime_args(st, 8, ncores=f.BH_NCORES, mb=2, b_chunk=bc)
        assert len(rt) == f.BH_NCORES
        lens = {len(r) for r in rt}
        assert len(lens) == 1
        seen = set()
        for c, row in enumerate(rt):
            assert row[0] == c
            for bi in range(row[4]):
                si, sj, row0, raw_slot = row[5 + bi * 4 : 5 + bi * 4 + 4]
                db, slot = raw_slot >> 8, raw_slot & 0xFF
                assert 0 <= db < bc and 0 <= si < st and 0 <= sj < st
                assert slot in (0, 1) and row0 % 2 == 0
                key = (db, si, sj, row0)
                assert key not in seen
                seen.add(key)
        assert len(seen) == bc * st * st * (f.TILE // 2)


@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("mb,expected", [(2, 813_152), (4, 1_169_504)])
def test_bh_128_b128_l1_budget(ta: bool, mb: int, expected: int) -> None:
    for b_chunk in (1, 2, 4, 6):
        pl = f.pool_layout_bytes(4, 8, 12, mb=mb, transpose_a=ta, ncores=f.BH_NCORES, b_chunk=b_chunk)
        assert pl["total_l1"] == expected
        assert pl["pool_size"] % f.BFP8_TILE_BYTES == 0
        assert pl["pool_size"] % f.BF16_TILE_BYTES == 0
        assert pl["pool_size"] % f.FP32_TILE_BYTES == 0
        assert pl["total_l1"] <= f.BH_L1_CAP_85
        assert pl["xc_need"] <= pl["p2_p"]
    ok, reason = f.eligible_shape(128, 128, 256, 384, ncores=f.BH_NCORES, mb=mb)
    assert ok and reason == "ok"


def test_bh_512_b4_1pass_declines_cleanly() -> None:
    ok2, r2 = f.eligible_shape(4, 512, 256, 384, ncores=f.BH_NCORES, mb=2)
    assert not ok2 and r2.startswith("l1:")
    pl_rt = f.pool_layout_bytes(16, 8, 12, mb=1, transpose_a=False, ncores=f.BH_NCORES)
    assert pl_rt["x_buf"] == 3 * 8 * 32 * f.BFP8_TILE_BYTES
    assert pl_rt["rt_total"] == 409_600
    assert pl_rt["total_l1"] > f.BH_L1_CAP_85


@pytest.mark.parametrize("st", [8, 4])
def test_bh_owner_map_work_steal_and_runtime_args(st: int) -> None:
    owners = f.x_owner_map(st, st, ncores=f.BH_NCORES)
    assert len(owners) == st * st
    assert all(0 <= c < f.BH_NCORES and slot == 0 for c, slot in owners.values())

    slices, balance = f.work_steal_plan(st, st, ncores=f.BH_NCORES)
    assert len(slices) == f.BH_NCORES
    total_rows = sum(s[3] for core in slices for s in core)
    assert total_rows == st * st * f.TILE
    assert balance >= 0.90

    rt = f.build_core_runtime_args(st, 8, ncores=f.BH_NCORES, mb=2)
    assert len(rt) == f.BH_NCORES
    assert sum(row[2] for row in rt) == 256
    assert sum(row[3] for row in rt) == st * st
    row_lens = {len(row) for row in rt}
    assert len(row_lens) == 1, f"variable runtime arg lengths: {row_lens}"
    target_len = next(iter(row_lens))
    for c, row in enumerate(rt):
        assert row[0] == c
        active_len = 5 + 4 * row[4]
        assert active_len <= target_len
        assert all(v == 0 for v in row[active_len:])


def test_bres_t2_fuse_precision_defaults_and_kernel_invariants() -> None:
    py_src = (ROOT / "tt_bio" / "bres_t2_fuse.py").read_text()
    cpp_src = (ROOT / "tt_bio" / "kernels" / "bres_t2_fuse" / "compute.cpp").read_text()

    # Defaults match BH 69 trimul_tail_res precision fixes (HiFi4 LN/epilogue, HiFi2 matmuls, precise bfp8 pack, fp32 SFPU add).
    assert 'os.environ.get("BRES_T2_FID", "hifi4")' in py_src
    assert 'os.environ.get("BRES_T2_P1_FID", "hifi2")' in py_src
    assert 'os.environ.get("BRES_T2_P2_FID", "hifi2")' in py_src
    assert 'env_flag("BRES_T2_Z8_FP32", True)' in py_src
    assert 'env_flag("BRES_T2_BFP8_PRECISE", True)' in py_src
    assert "bfp8_pack_precise=bfp8_precise" in py_src
    assert "defines=compute_defines" in py_src

    assert "MathFidelity::LoFi" not in cpp_src
    assert "mm_fid.hpp" in cpp_src
    assert "p1_block_math<P1_FID, TB>" in cpp_src
    assert "mm_fid::block<P2_FID>" in cpp_src
    assert "add_binary_tile_init()" in cpp_src
    assert "sigmoid_tile_init();" in cpp_src
    assert "sigmoid_lut2_init();" in cpp_src
    assert "BRES_T2_Z8_FP32" in cpp_src


@pytest.mark.parametrize("cz_tiles,expected_pw1", [(10, 1_087_584), (12, 1_103_968), (14, 1_120_352)])
@pytest.mark.parametrize("ta", [False, True])
def test_wh_512_cx128_8x8_bdepth1_fits(cz_tiles: int, expected_pw1: int, ta: bool) -> None:
    """Single-buffered Phase 1 B (P1_B_DEPTH=1) fits 512x512 c_x=128 c_z=320/384/448 on WH 8x8."""
    pl = f.pool_layout_bytes(
        16, 4, cz_tiles, mb=2, transpose_a=ta, ncores=64, b_chunk=1, persist_w=True, b_depth=1
    )
    assert pl["total_l1"] <= f.WH_L1_CAP_85
    if ta:
        assert pl["total_l1"] == expected_pw1
    assert pl["xc_need"] <= pl["p2_p"]
    ok, reason = f.eligible_shape(1, 512, 128, cz_tiles * f.TILE, ncores=64, mb=2, b_depth=1)
    assert ok and reason == "ok"


@pytest.mark.parametrize("cz_tiles,mb,expected_total", [
    (10, 2, 1_087_584),
    (12, 2, 1_103_968),
    (14, 1, 1_116_256),
])
def test_wh_512_cx128_8x8_z_bf16_fits(cz_tiles: int, mb: int, expected_total: int) -> None:
    """bf16 z/out (Z_BF16=1) fits 512x512 c_x=128 c_z=320/384/448 on WH 8x8."""
    pl = f.pool_layout_bytes(
        16, 4, cz_tiles, mb=mb, transpose_a=True, ncores=64, b_chunk=1, persist_w=True, b_depth=1, z_bf16=True
    )
    assert pl["total_l1"] <= f.WH_L1_CAP_85
    assert pl["total_l1"] == expected_total
    ok, reason = f.eligible_shape(1, 512, 128, cz_tiles * f.TILE, ncores=64, mb=mb, b_depth=1, z_bf16=True)
    assert ok and reason == "ok"


@pytest.mark.parametrize("cz_tiles,mb", [(10, 2), (12, 2), (14, 1)])
def test_wh_plan_fusion_z_bf16_fits(cz_tiles: int, mb: int) -> None:
    plan = f.plan_wh_fusion(16, 4, cz_tiles, ncores=64, mb=mb, b_depth=1, z_bf16=True)
    assert plan.mb == mb
    assert max(plan.phase1_ta0_bytes, plan.phase1_ta1_bytes, plan.phase2_bytes) <= f.WH_L1_CAP_85


def test_bres_t2_fuse_z_bf16_kernel_wiring() -> None:
    common_hpp = (ROOT / "tt_bio" / "kernels" / "bres_t2_fuse" / "common.hpp").read_text()
    for name in ("reader.cpp", "writer.cpp", "compute.cpp"):
        src = (ROOT / "tt_bio" / "kernels" / "bres_t2_fuse" / name).read_text()
        assert "BRES_T2_Z_BF16" in src
        assert "Z_TILE_BYTES" in src
    assert "bool Z_BF16 = false" in common_hpp
    assert "Z_TILE_BYTES = Z_BF16 ? BF16_TILE_BYTES : BFP8_TILE_BYTES" in common_hpp


