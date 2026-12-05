"""Pair-track projections ``[.., M, K] x [K, N]`` on ``experimental.minimal_matmul``.

AF2's pair projections outside the trimul in-projection and qkv/g go through ``ops.linear`` with
a core grid, and their VJP's dX through ``ttnn.matmul(transpose_b=True)``; both run ttnn's
``bmm_large_block`` at 130-150 GB/s on Blackhole. At the BindCraft 2 round's 288-token grid
(M = 82944) minimal_matmul with a swept block config runs the same products 1.2-2.2x faster and
reads closer to float64 (rel L2 0.00169 against 0.00172; not bit-identical, the K blocks fold
differently): pair-transition fc2 810 -> 367 us, the OPM out-projection 1098 -> 686 us
(perf/bcp_evo/out/mm_pair_bench.json against the block profile perf/bcp_evo/out/prof_blk).

``matmul`` returns the product or None, and None means the caller runs its own call unchanged.
minimal_matmul takes no transpose, so a ``transpose_b`` call gets the weight transposed once and
cached. The cache holds the weight as well as its transpose, because a ttnn tensor takes no weak
reference and an id alone could hand a recycled id a stale transpose. So an entry keeps its weight
on card after the model that owned it is gone, and whoever drops a model calls `forget`.
"""

from __future__ import annotations

import sys

import ttnn

from .envflags import env_flag

#: The lever. Default OFF and release-gated; armed by `bindcraft2.fast_round()`.
PAIR_MM_FUSED = env_flag("TT_BIO_PAIR_MM", False)
#: On Wormhole, serve the bias-free, activation-free calls from `pair_linear` (weight resident in L1) first.
PAIR_LINEAR_WH = env_flag("TT_BIO_PAIR_LINEAR", True)

def armed() -> bool:
    """The process flag (a BindCraft 2 round), or the `pair_mm` lever of the model folding now."""
    if PAIR_MM_FUSED:
        return True
    from .tenstorrent import lever
    return lever("pair_mm")


#: Rows below this keep ttnn's plan: the MSA and single tracks were not swept.
MIN_ROWS = 128 * 128

#: (kt, nt) -> (M_block, K_block, N_block, subblock_h, subblock_w), the fastest config of
#: mm_pair_bench at [1, 288, 288, K]. Keys not here keep ttnn's plan.
_BLOCK = {
    (4, 4): (8, 4, 1, 4, 1),
    (4, 8): (8, 4, 2, 2, 2),
    (4, 12): (4, 4, 2, 2, 2),
    (4, 16): (4, 4, 4, 1, 4),
    (4, 32): (8, 4, 4, 1, 4),
    (12, 4): (8, 4, 1, 4, 1),
    (16, 4): (8, 8, 1, 4, 1),
    (32, 4): (8, 8, 2, 2, 2),
}
#: RFD4's pair transition (384 -> 768 -> 384), reached only under the `pair_mm_tr` lever (RFD4's
#: `--fast` set), so no other model's 384 <-> 768 linear changes kernel. mm_sweep at [1, 128, 128, K]
#: on Blackhole, AICLK 1350 (perf/rfd4/bfp8/mm_sweep.py), per input dtype pair:
#: bf16: fc1 0.402 -> 0.226 ms, fc2 0.283 -> 0.190 ms against ttnn.linear, float64 error unchanged.
#: bfloat8_b (`transition_b8`): fc1 reads a bf16 x and bfp8 weights and writes bfp8 (0.255 -> 0.146 ms
#: against ttnn.linear's bfp8 call), fc2 reads both bfp8 (0.193 -> 0.140 ms).
#: Any other bfp8 call declines.
_BLOCK_TR = {
    "bf16": {
        (12, 24): (8, 4, 4, 1, 4), (24, 12): (4, 4, 2, 2, 2),
        # RFD4 TriMul at c_z=384, hidden=256 (mbs=4, M=262144, swept on BH 1350 MHz):
        # gp_in 6.43 -> 2.96 ms, gp_in_dX 7.99 -> 2.08 ms, out_proj 2.58 -> 1.03 ms,
        # out_dX 1.65 -> 0.99 ms, g_out 2.81 -> 1.25 ms.
        (12, 32): (8, 4, 4, 1, 4), (32, 12): (8, 8, 2, 2, 2),
        (8, 12): (8, 8, 2, 2, 2), (12, 8): (8, 6, 4, 1, 4),
        (12, 12): (8, 6, 2, 2, 2),
    },
    "b8": {
        (12, 24): (8, 6, 4, 1, 4), (24, 12): (4, 6, 2, 2, 2),
        (12, 32): (8, 4, 4, 1, 4), (32, 12): (8, 8, 2, 2, 2),
        (8, 12): (4, 8, 2, 2, 2), (12, 8): (8, 6, 4, 1, 4),
        (12, 12): (8, 6, 2, 2, 2),
    },
}

#: (calls served, calls declined), cumulative; sample at a round boundary.
STATS = [0, 0]
#: Declines by (rows, K, N, transpose_b, why), for finding the next shape worth sweeping.
DECLINED: dict = {}
_WT: dict = {}


def _transposed(w):
    hit = _WT.get(id(w))
    if hit is None or hit[0] is not w:
        hit = _WT[id(w)] = (w, ttnn.transpose(w, -2, -1))
    return hit[1]


def forget() -> None:
    """Drop every cached transpose, and with it the last reference to an evicted weight.

    `bindcraft2.TrunkPool` calls this when it evicts a checkpoint. Without it every eviction
    left that checkpoint's pair weights and their transposes on card, and a `resident=1`
    campaign on the five multimer models reloads a trunk most rounds
    (github.com/moritztng/tt-bio/issues/18). The live trunk's entries go too and are rebuilt on
    their next dX, one transpose per weight.
    """
    _WT.clear()


def config(x, w, transpose_b: bool = False):
    """The block config for ``x @ op(w)``, or None if this call is not in the swept class."""
    dts = (x.dtype, w.dtype)
    if (not set(dts) <= {ttnn.bfloat16, ttnn.bfloat8_b} or len(w.shape) != 2
            or x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT):
        return None
    bf16 = dts == (ttnn.bfloat16, ttnn.bfloat16)
    from .tenstorrent import lever
    tr = _BLOCK_TR["bf16" if bf16 else "b8"] if lever("pair_mm_tr") else {}
    table = {**_BLOCK, **tr}
    shape = [int(d) for d in x.shape]      # ttnn.Shape does not support slicing
    K, N = (int(w.shape[1]), int(w.shape[0])) if transpose_b else (int(w.shape[0]), int(w.shape[1]))
    if shape[-1] != K or K % 32 or N % 32:
        return None
    rows = 1
    for d in shape[:-1]:
        rows *= d
    blk = table.get((K // 32, N // 32))
    if blk is None or rows < MIN_ROWS:
        return None
    # A ragged pair grid (AF2-IG at 195 x 195) is tiles padded per row, which minimal_matmul runs
    # as they lie, the last M block partial. Whole-tile grids keep the divisibility they were
    # swept and graded under. Measured on Wormhole at [1,195,195,K], every block
    # of the table at float64 rel L2 0.0017 like the shipped linear (perf/spd/af2_pair_linear_sweep.py).
    Mb, Kb, Nb, sh, sw = blk
    ragged = shape[-2] % 32 != 0
    if (not ragged and (rows % 32 or (rows // 32) % Mb)) or (K // 32) % Kb or (N // 32) % Nb:
        return None
    from .tenstorrent import COMPUTE_GRID_MAIN, _mm_core_coord
    return ttnn.MinimalMatmulConfig(
        M_block_size=Mb, K_block_size=Kb, N_block_size=Nb, subblock_h=sh, subblock_w=sw,
        compute_with_storage_grid_size=_mm_core_coord(*COMPUTE_GRID_MAIN))


def _narrow(x, w, transpose_b: bool = False) -> bool:
    """A pair-sized call whose K or N is below one tile (AF2's pair-bias projection [.., 128] x [128, 4] and
    its dX [.., 4] x [4, 128]): outside minimal_matmul's class, served by `pair_linear` on Wormhole,
    2.9x and 3.2x over ttnn.linear at [1,224,224,128] on .107."""
    if (x.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat16 or len(w.shape) != 2
            or x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT):
        return False
    shape = [int(d) for d in x.shape]
    K, N = (int(w.shape[1]), int(w.shape[0])) if transpose_b else (int(w.shape[0]), int(w.shape[1]))
    rows = 1
    for d in shape[:-1]:
        rows *= d
    return shape[-1] == K and rows >= MIN_ROWS and min(K, N) < 32 and max(K, N) % 32 == 0


def _wormhole() -> bool:
    if not PAIR_LINEAR_WH:
        return False
    from .tenstorrent import is_wormhole
    return is_wormhole()


def _decline(x, w, transpose_b, why):
    STATS[1] += 1
    try:
        rows = 1
        for d in [int(d) for d in x.shape][:-1]:
            rows *= d
        key = (rows, int(x.shape[-1]), int(w.shape[0 if transpose_b else -1]), transpose_b, why)
    except Exception:
        key = ("?", why)
    DECLINED[key] = DECLINED.get(key, 0) + 1


def or_linear(linear, x, w, bias=None, *, activation=None, compute_kernel_config=None, dtype=None,
              core_grid=None, **kw):
    """``linear(x, w, ...)`` with `matmul` asked first where the lever is armed.

    `ops.linear` takes it, and so does the tape shim's ``ttnn.linear``: the shipped pair modules
    call ``ttnn.linear`` directly, so a BindCraft 2 round's checkpoint forward and recompute
    reached the lever only through the shim (936 [1,224,224,128] x [128,128] calls a round).
    """
    if set(kw) <= {"memory_config"} and armed():
        out = matmul(x, w, bias, compute_kernel_config, dtype,
                     memory_config=kw.get("memory_config"), activation=activation)
        if out is not None:
            return out
    return linear(x, w, bias=bias, activation=activation, compute_kernel_config=compute_kernel_config,
                  dtype=dtype, core_grid=core_grid, **kw)


#: Activations minimal_matmul applies at pack, on the fp32 DST. ReLU only: it is a sign test, so
#: relu(round(v)) == round(relu(v)) and fusing it moves no bit against a separate relu.
_ACTIVATIONS = {"relu": ttnn.UnaryOpType.RELU}


def matmul(x, w, bias=None, compute_kernel_config=None, dtype=None, transpose_b: bool = False,
           memory_config=None, activation=None):
    """``act(x @ op(w) (+ bias))`` on minimal_matmul, DRAM out, or None to leave the call alone."""
    if not armed():
        return None
    # AF2's pair-bias projection under BindCraft 2's tape: the shim's `ttnn.linear` unwraps it and
    # comes back here with the values. A taped tensor exists only once the training stack is loaded,
    # so look it up rather than import it (inference never reaches tt_bio.autograd).
    ag = sys.modules.get(f"{__package__}.autograd")
    if ag is not None and (isinstance(x, ag.Tensor) or isinstance(w, ag.Tensor)):
        return None
    if activation is not None and not (isinstance(activation, str) and activation in _ACTIVATIONS):
        _decline(x, w, transpose_b, "activation")
        return None
    if memory_config is not None and memory_config.buffer_type != ttnn.BufferType.DRAM:
        _decline(x, w, transpose_b, "l1_out")
        return None
    cfg = config(x, w, transpose_b)
    if (bias is None and activation is None and dtype in (None, ttnn.bfloat16)
            and x.dtype == ttnn.bfloat16 and w.dtype == ttnn.bfloat16
            and (cfg is not None or _narrow(x, w, transpose_b)) and _wormhole()):
        from . import pair_linear
        out = pair_linear.matmul(x, _transposed(w) if transpose_b else w, compute_kernel_config)
        if out is not None:
            STATS[0] += 1
            return out
    if cfg is None:
        _decline(x, w, transpose_b, "class")
        return None
    try:
        out = ttnn.experimental.minimal_matmul(
            input_tensor=x, weight_tensor=_transposed(w) if transpose_b else w,
            bias_tensor=bias, compute_kernel_config=compute_kernel_config,
            fused_activation=(ttnn.UnaryWithParam(_ACTIVATIONS[activation])
                              if activation else None),
            dtype=dtype, config=cfg)
    except Exception:
        _decline(x, w, transpose_b, "refused")
        return None
    STATS[0] += 1
    return out
