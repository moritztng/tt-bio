"""A DRAM refusal met while T1's outputs are live is charged to T1, not to the fused in-projection.

T1 runs the whole hidden as one channel-loop iteration, so charging its refusal to the fused budget as
"4 x hidden channels" halved that budget below one 32-channel chunk. ESMFold2 at 1536 tokens on Wormhole then ran
every trimul at a sub-tile chunk with its slices joined on the host, ~12 min per trunk step instead of ~25 s.
"""
import pytest

from tt_bio import tenstorrent as T

GIB = 2 ** 30


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(T, "_TRIMUL_INPROJ_FUSED_CAP", {})
    monkeypatch.setattr(T, "_TRIMUL_T1_HALVINGS", {})
    monkeypatch.setattr(T, "_TRIMUL_CHUNK_CLASH", {})
    monkeypatch.setattr(T, "_SUB_TILE_SLICE_WEDGES", False)
    monkeypatch.setattr(T, "_trimul_chunk_size", lambda *a: T.TRIANGLE_MULT_CHUNK_SIZE)
    monkeypatch.setattr(T, "_dram_total_bytes", lambda: 12 * GIB)


@pytest.mark.parametrize("hidden", [128, 256])
def test_a_t1_refusal_keeps_the_incumbent_at_a_whole_tile(hidden):
    # what charging the fused budget did
    T._record_trimul_inproj_oom(1536, hidden, 1, 4 * hidden * 1536 * 1536 * 2)
    assert T._trimul_inproj_chunk_cap(1536, hidden, 1, 32) < 32
    T._TRIMUL_INPROJ_FUSED_CAP.clear()

    assert T._t1_refused_chunk(1536, hidden, 1) == 32
    assert not T._TRIMUL_INPROJ_FUSED_CAP


def test_each_t1_refusal_halves_only_t1s_cap_at_that_shape():
    cap, other = T._t1_cap(1536, 256, 1), T._t1_cap(1024, 256, 1)
    T._t1_refused_chunk(1536, 256, 1)
    assert T._t1_cap(1536, 256, 1) == cap // 2
    assert T._t1_cap(1024, 256, 1) == other
    assert T._trimul_inproj_budget(1536, 256, 1) == T._TRIMUL_INPROJ_FUSED_BYTES


def test_a_refusal_without_t1_still_narrows_and_a_restart_forgets_both():
    T._t1_refused_chunk(1536, 256, 1)
    T._record_trimul_inproj_oom(1536, 256, 1, 4 * 32 * 1536 * 1536 * 2)
    assert T._trimul_inproj_chunk_cap(1536, 256, 1, 32) < 32
    T.forget_trimul_inproj_refusals()
    assert not T._TRIMUL_T1_HALVINGS and not T._TRIMUL_INPROJ_FUSED_CAP
