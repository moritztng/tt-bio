"""Triangle attention's large-S fused plan over every 32-token bucket above the q-split cap, Wormhole Galaxy grid.

Before the Wormhole cost weights, `per_core_cost` priced an online-softmax rescale at one q row, so 1408 tokens
(44 tiles) took q352 k128, 11 k chunks, and ran 1.48x its H^3 neighbours. No device: plans only.
"""
import pytest

pytest.importorskip("ttnn")
from tt_bio import triatt_sdpa as TS  # noqa: E402

BUCKETS = range(TS._Q_SPLIT_MAX_S + 32, 2048 + 1, 32)
HEADS = (4, 8, 10)


@pytest.mark.parametrize("heads", HEADS)
def test_no_bucket_plans_more_than_four_k_chunks(heads):
    for n in BUCKETS:
        pairs = TS.fused_pairs(n, heads, 32, TS.REF_CORES_WH, arch="wormhole")
        if pairs:
            qc, kc = pairs[0]
            assert -(-n // kc) <= 4, (n, heads, qc, kc)


def test_measured_picks():
    # sw5 (.108, bf16, 4 heads, 1000 MHz): the fastest dividing pair at each size.
    assert TS.fused_pairs(1408, 4, 32, TS.REF_CORES_WH, arch="wormhole")[0] == (128, 1408)
    assert TS.fused_pairs(1280, 4, 32, TS.REF_CORES_WH, arch="wormhole")[0] == (160, 1280)


def test_blackhole_and_unnamed_keep_unit_weights():
    for n in BUCKETS:
        assert TS.fused_pairs(n, 4, 32, 110, arch="blackhole") == TS.fused_pairs(n, 4, 32, 110)
