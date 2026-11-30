"""Triangle attention's large-S fused plan over every 32-token bucket above the q-split cap, Wormhole Galaxy grid.

Two cliffs this walk guards: unit weights priced an online-softmax rescale at one q row, so 1408 tokens took q352 k128
(11 k chunks, 1.48x its H^3 neighbours); and dividing pairs ranked ahead of padded ones, so 1248 tokens with 10 heads
took q416 k96 (13 k chunks, 211.7 ms against padded q192 k256's 127.0). No device: plans only.
"""
import pytest

pytest.importorskip("ttnn")
from tt_bio import triatt_sdpa as TS  # noqa: E402

BUCKETS = range(TS._Q_SPLIT_MAX_S + 32, 2048 + 1, 32)
HEADS = (4, 8, 10)


@pytest.mark.parametrize("heads", HEADS)
def test_no_bucket_plans_a_degenerate_k_chunk(heads):
    # The cliffs ran 11-20 k chunks; the fit's widest plan up to 1792 is 7. From 1824 at 8 heads the persistent
    # mask (seq * q / 1024 tiles) leaves only k192 with a q that lights the grid, 10-11 chunks (the old plan: 16).
    for n in (b for b in BUCKETS if b <= 1792):
        pairs = TS.large_s_pairs(n, heads, 32, TS.REF_CORES_WH, arch="wormhole")
        assert pairs, (n, heads)
        qc, kc, _pad = pairs[0]
        assert -(-n // kc) <= 8, (n, heads, qc, kc)


def test_measured_picks():
    # sw5/sw6 (8x9 Wormhole, bf16, 1000 MHz): the fastest measured pair at each cell.
    pick = lambda n, h: TS.large_s_pairs(n, h, 32, TS.REF_CORES_WH, arch="wormhole")[0]
    assert pick(1408, 4)[1:] == (512, True)      # q256 k512 padded 63.9 ms vs dividing q128 k1408 79.7
    assert pick(1248, 10)[2] is True              # padded 127.0 ms vs dividing q416 k96 211.7
    assert pick(1120, 4)[1:] == (1152, True)     # q192 k1152 padded 26.1 vs q160 k1120 31.7
    assert pick(1280, 4) == (160, 1280, False)    # 40.9 ms, the dividing pick stands
    assert pick(1152, 4) == (192, 1152, False)    # 26.7
    assert pick(1536, 10) == (256, 512, False)    # 206.0


def test_blackhole_keeps_dividing_unit_weights():
    for n in BUCKETS:
        assert TS.large_s_pairs(n, 4, 32, 110, arch="blackhole") == tuple(
            (q, k, False) for q, k in TS.fused_pairs(n, 4, 32, 110))
