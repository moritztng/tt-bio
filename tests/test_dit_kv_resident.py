"""Card-free unit tests for `sdpa_generic.build(kv_resident=True)` (dit_kv_res)."""
import pytest

ttnn = pytest.importorskip("ttnn")

from tt_bio import sdpa_generic as SG  # noqa: E402

CKC = (ttnn.MathFidelity.HiFi4, False, True, False)


def _plan(n, q_chunk, factor):
    """OpenDDE v2's Blackhole token DiT attention: 5 samples, 16 heads of 64 lanes, k chunk 256, `dit_qbox` boxes."""
    qkv = SG._ShapeOnly([5, 16, n, 64], ttnn.bfloat16)
    mask = SG._ShapeOnly([1, 16, n, n], ttnn.float32)
    boxes = SG.box_split(5, 16, n // q_chunk, 110)[1]
    return SG.plan(qkv, qkv, qkv, mask, qkv, q_chunk, 256, (11, 10), CKC, 1.0, None, factor, None, boxes)


@pytest.mark.parametrize("n,q_chunk", [(512, 128), (1024, 256), (2048, 256)])
@pytest.mark.parametrize("mask_dtype", [ttnn.float32, ttnn.bfloat16])
def test_whole_head_kv_fits_l1_at_the_served_shapes(n, q_chunk, mask_dtype):
    p = _plan(n, q_chunk, n // 256)
    assert p["k_num_chunks"] == n // 256
    # the ring holds exactly one head: chunk c returns to the address it was first written at
    assert p["k_tiles"] == p["Skt"] * p["DHt"] and p["v_tiles"] == p["Skt"] * p["vDHt"]
    assert SG.cb_fits_l1(p, wormhole=False, mask_dtype=mask_dtype, one_k_trim=True)


def test_the_reader_twin_skips_the_dram_read_only_after_the_first_q_chunk():
    reader = (SG.qkv_fused_kernel_dir() / "dataflow/reader_interleaved.cpp").read_text()
    for x in "kv":
        skip = (f"#ifdef KV_RESIDENT\n                        if (q_iter > 0) {{\n"
                f"                            cb_reserve_back(cb_{x}_in, {x}_chunk_tiles);\n"
                f"                            cb_push_back(cb_{x}_in, {x}_chunk_tiles);\n"
                "                        } else\n#endif\n                        if (should_receive) {")
        assert reader.count(skip) == 1


def test_the_lever_is_registered_and_graded():
    from tt_bio import tenstorrent as T
    assert "dit_kv_res" in T.LEVERS and "dit_kv_res" not in T.UNGRADED_LEVERS
