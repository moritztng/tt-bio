"""triatt_sdpa.head_boxes: a head group's boxes cover exactly its heads, every batch and every q chunk,
once each, one head and one q chunk a core, within the grid (card-free)."""
import pytest

pytest.importorskip("ttnn")
from tt_bio import triatt_sdpa as T  # noqa: E402


@pytest.mark.parametrize("B,H,g,seq,q_chunk,cores", [(256, 16, 8, 1952, 192, 110), (256, 16, 8, 1952, 256, 64),
                                                     (160, 16, 4, 1952, 256, 64), (7, 16, 8, 1952, 192, 110)])
def test_head_boxes_cover_group_once(B, H, g, seq, q_chunk, cores):
    q_num = -(-seq // q_chunk)
    q_pf = T.q_parallel_factor(seq, g, q_chunk, cores, cap=0)
    split = (cores // (g * q_pf), g, q_pf)
    seen = {}
    for h0 in range(0, H, g):
        boxes = T.head_boxes(B, q_num, split, h0)
        assert len(boxes) <= cores
        for lb, lbe, ln, lne, lq, lqe in boxes:
            assert lne - ln == 1 and lqe - lq == 1 and h0 <= ln < h0 + g
            for b in range(lb, lbe):
                seen[(b, ln, lq)] = seen.get((b, ln, lq), 0) + 1
    assert seen == {(b, h, j): 1 for b in range(B) for h in range(H) for j in range(q_num)}
