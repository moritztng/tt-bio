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
    (4, 20): (4, 4, 4, 1, 4),
    (4, 32): (8, 4, 4, 1, 4),
    (12, 4): (8, 4, 1, 4, 1),
    (16, 4): (8, 8, 1, 4, 1),
    (20, 4): (8, 4, 1, 4, 1),
    (32, 4): (8, 8, 2, 2, 2),
}
#: RFD4's pair projections (PairTransition 384 <-> 768, TriMul 384 <-> 1024 / 256 <-> 384 / 384 <-> 384,
#: and narrow pair-bias 384 <-> 12/24), reached only under the `pair_mm_tr` lever, so no other model's
#: linears change kernel. Swept on Blackhole Galaxy (12x10, AICLK 1350 MHz) at mbs=4 (M=65536, 262144)
#: with float64 cos >= 0.9999986:
#:   (12, 24): 4.473 -> 2.283 ms; (24, 12): 5.225 -> 2.042 ms; (12, 32): 5.968 -> 3.053 ms (BH m=16);
#:   (32, 12): 1.122 -> 0.676 ms; (8, 12): 1.884 -> 1.048 ms; (12, 12): 0.533 -> 0.335 ms (Kb=6);
#:   (12, 1) [384->12/24]: 1.38 -> 0.679 ms; (1, 12) [12/24->384]: 1.77 -> 0.787 ms.
_BLOCK_TR = {
    "bf16": {
        (12, 24): (8, 4, 4, 1, 4), (24, 12): (8, 8, 2, 4, 1),
        (12, 32): (8, 4, 4, 1, 4), (32, 12): (8, 8, 2, 2, 2),
        (12, 44): (8, 4, 4, 1, 4), (44, 12): (8, 11, 2, 2, 2),
        (8, 12): (8, 8, 2, 1, 2), (12, 8): (8, 6, 4, 1, 4),
        (12, 12): (8, 6, 2, 2, 2),
    },
    "b8": {
        (12, 24): (8, 6, 4, 1, 4), (24, 12): (8, 8, 2, 4, 1),
        (12, 32): (8, 4, 4, 1, 4), (32, 12): (8, 8, 2, 2, 2),
        (12, 44): (8, 4, 4, 1, 4), (44, 12): (8, 11, 2, 2, 2),
        (8, 12): (4, 8, 2, 2, 2), (12, 8): (8, 6, 4, 1, 4),
        (12, 12): (8, 6, 2, 2, 2),
    },
}
#: Blackhole-only (12x10, 1.46 MB L1) HiFi4 overrides swept on BH Galaxy (1350 MHz, M=262144):
#: (12, 44) fused in_proj+g_out fwd: bf16 h4 4.785 -> 4.103 ms, b8 h4 4.108 -> 2.845 ms;
#: (44, 12) fused in_proj+g_out dX:  bf16 h4 2.838 -> 2.755 ms, b8 h2 2.360 -> 1.919 ms;
#: (12, 32) [262144, 384] @ [384, 1024]: bf16 h4 3.556 -> 3.053 ms, b8 h4 3.191 -> 2.830 ms;
#: (12, 24)/(24, 12) PairTransition, (12, 12)/(12, 8)/(8, 12) pair linears.
_BLOCK_TR_BH = {
    "bf16": {
        (12, 44): (16, 4, 4, 1, 4), (44, 12): (16, 11, 3, 4, 1),
        (12, 32): (16, 6, 4, 1, 4),
        (12, 24): (8, 4, 3, 4, 1), (24, 12): (16, 12, 2, 4, 1),
        (12, 12): (8, 4, 2, 2, 2), (12, 8): (8, 4, 8, 2, 2), (8, 12): (8, 8, 4, 1, 4),
    },
    "b8": {
        (12, 44): (16, 3, 11, 4, 1), (44, 12): (16, 11, 2, 4, 1),
        (12, 32): (16, 6, 4, 1, 4),
        (12, 24): (8, 3, 3, 4, 1), (24, 12): (16, 12, 2, 2, 2),
    },
}
#: Blackhole-only (12x10) HiFi2 overrides swept on BH Galaxy (1350 MHz, M=262144):
#: (12, 44) bf16 h2 4.413 -> 3.900 ms, b8 h2 2.502 -> 2.013 ms;
#: (12, 24) bf16 h2 2.467 -> 2.004 ms, b8 h2 1.349 -> 1.153 ms;
#: (44, 12) bf16 h2 2.679 -> 2.537 ms; (24, 12) bf16 h2 1.613 -> 1.549 ms, b8 h2 1.161 -> 1.128 ms;
#: (12, 12) bf16 h2 1.225 -> 1.131 ms; (12, 8) bf16 h2 1.008 -> 0.906 ms.
_BLOCK_TR_BH_H2 = {
    "bf16": {
        (12, 44): (32, 2, 4, 4, 1), (44, 12): (8, 22, 3, 4, 1),
        (12, 24): (32, 4, 3, 4, 1), (24, 12): (16, 12, 3, 4, 1),
        (12, 12): (8, 12, 6, 2, 2), (12, 8): (4, 12, 8, 2, 2),
    },
    "b8": {
        (12, 44): (16, 4, 4, 4, 1), (44, 12): (16, 11, 2, 4, 1),
        (12, 24): (8, 12, 6, 4, 1), (24, 12): (16, 8, 2, 2, 2),
    },
}
#: Narrow tile-padded pair-bias projections (K or N in 1..31, Blackhole only; Wormhole keeps `pair_linear`).
_BLOCK_TR_NARROW = {
    (12, 1): (8, 12, 1, 4, 1),
    (1, 12): (4, 1, 4, 2, 2),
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


def config(x, w, transpose_b: bool = False, compute_kernel_config=None):
    """The block config for ``x @ op(w)``, or None if this call is not in the swept class."""
    dts = (x.dtype, w.dtype)
    if (not set(dts) <= {ttnn.bfloat16, ttnn.bfloat8_b} or len(w.shape) != 2
            or x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT
            or x.is_sharded() or w.is_sharded()):
        return None
    bf16 = dts == (ttnn.bfloat16, ttnn.bfloat16)
    from .tenstorrent import COMPUTE_GRID_MAIN, _mm_core_coord, lever
    has_tr = lever("pair_mm_tr")
    tr = _BLOCK_TR["bf16" if bf16 else "b8"] if has_tr else {}
    table = {**_BLOCK, **tr}
    shape = [int(d) for d in x.shape]      # ttnn.Shape does not support slicing
    K, N = (int(w.shape[1]), int(w.shape[0])) if transpose_b else (int(w.shape[0]), int(w.shape[1]))
    if shape[-1] != K:
        return None
    narrow_pad = (has_tr and bf16 and not _wormhole()
                  and min(K, N) < 32 and min(K, N) > 0 and max(K, N) % 32 == 0)
    if (K % 32 or N % 32) and not narrow_pad:
        return None
    rows = 1
    for d in shape[:-1]:
        rows *= d
    Kt, Nt = -(-K // 32), -(-N // 32)
    blk = _BLOCK_TR_NARROW.get((Kt, Nt)) if narrow_pad else table.get((Kt, Nt))
    if blk is None or rows < MIN_ROWS:
        return None
    # A ragged pair grid (AF2-IG at 195 x 195) is tiles padded per row, which minimal_matmul runs
    # as they lie, the last M block partial. Whole-tile grids keep the divisibility they were
    # swept and graded under. Measured on Wormhole at [1,195,195,K], every block
    # of the table at float64 rel L2 0.0017 like the shipped linear (perf/spd/af2_pair_linear_sweep.py).
    ragged = shape[-2] % 32 != 0
    if has_tr and not narrow_pad and COMPUTE_GRID_MAIN[0] >= 12:
        dt_key = "bf16" if bf16 else "b8"
        is_h2 = (compute_kernel_config is not None
                 and getattr(compute_kernel_config, "math_fidelity", None) == ttnn.MathFidelity.HiFi2)
        cands = (_BLOCK_TR_BH_H2[dt_key].get((Kt, Nt)), _BLOCK_TR_BH[dt_key].get((Kt, Nt))) if is_h2 else (
            _BLOCK_TR_BH[dt_key].get((Kt, Nt)),)
        for bh_blk in cands:
            if (bh_blk is not None and (ragged or (rows % 32 == 0 and (rows // 32) % bh_blk[0] == 0))
                    and Kt % bh_blk[1] == 0 and Nt % bh_blk[2] == 0):
                blk = bh_blk
                break
    Mb, Kb, Nb, sh, sw = blk
    if (not ragged and (rows % 32 or (rows // 32) % Mb)) or Kt % Kb or Nt % Nb:
        return None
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
    Accepts an unfused ``program_config`` in ``kw`` (such as ``_pair_proj_linear``'s fallback for
    ``TriMul.out_proj`` when taped ``x`` declined the pre-tape ``pair_mm.matmul`` check).
    """
    ok_kw = set(kw) <= {"memory_config", "program_config"}
    if ok_kw and "program_config" in kw:
        pc = kw["program_config"]
        ok_kw = pc is None or getattr(pc, "fused_activation", None) is None
    if ok_kw and armed():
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
    cfg = config(x, w, transpose_b, compute_kernel_config=compute_kernel_config)
    # In-place weight refold during training (e.g. `DeviceFolds.refold(..., in_place=True)`) mutates
    # registered parameter buffers without changing object identity; never cache `_WT` while training
    # parameters exist, so `transpose_b=True` dX always reads updated weights and records in traces.
    mutable_w = bool(ag is not None and ag._PARAMS)
    if (bias is None and activation is None and dtype in (None, ttnn.bfloat16)
            and x.dtype == ttnn.bfloat16 and w.dtype == ttnn.bfloat16
            and (cfg is not None or _narrow(x, w, transpose_b)) and _wormhole()):
        from . import pair_linear
        wt_pl = (ttnn.transpose(w, -2, -1) if mutable_w else _transposed(w)) if transpose_b else w
        try:
            out = pair_linear.matmul(x, wt_pl, compute_kernel_config)
        finally:
            if transpose_b and mutable_w:
                ttnn.deallocate(wt_pl)
        if out is not None:
            STATS[0] += 1
            return out
    if cfg is None:
        _decline(x, w, transpose_b, "class")
        return None
    wt = (ttnn.transpose(w, -2, -1) if mutable_w else _transposed(w)) if transpose_b else w
    try:
        out = ttnn.experimental.minimal_matmul(
            input_tensor=x, weight_tensor=wt,
            bias_tensor=bias, compute_kernel_config=compute_kernel_config,
            fused_activation=(ttnn.UnaryWithParam(_ACTIVATIONS[activation])
                              if activation else None),
            dtype=dtype, config=cfg)
    except Exception:
        _decline(x, w, transpose_b, "refused")
        return None
    finally:
        if transpose_b and mutable_w:
            ttnn.deallocate(wt)
    STATS[0] += 1
    return out
