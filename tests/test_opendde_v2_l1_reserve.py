"""Card-free: the residual-update L1 gate reserves the out projection's static CBs (c_z 512)."""
import ttnn

from tt_bio import mm_generic as G
from tt_bio.tenstorrent import _PAIR_L1_CONSUMER_RESERVE


def test_c512_out_proj_cbs_exceed_the_fixed_reserve():
    bf = ttnn.bfloat16
    c384 = G.static_cb_bytes((8, 12, 1, 2, 1), bf, bf, bf)
    c512 = G.static_cb_bytes((8, 8, 8, 2, 2), bf, bf, bf)
    assert c384 < _PAIR_L1_CONSUMER_RESERVE < c512
