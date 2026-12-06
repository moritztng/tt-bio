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

from pathlib import Path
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
#: Blackhole-only (12x10, 1.46 MB L1) M_block_size=16 overrides when (rows // 32) % 16 == 0.
#: Keeps proven K_block sizes so minimal_matmul partial-sum rounding stays aligned with origin/main;
#: bf16 pair projections (12,44), (44,12) H4, (8,12), (12,8), (12,12) route to `pair_wres_mm`
#: (full-K fp32 DST accumulation, zero cb_interm spills).
_BLOCK_TR_BH = {
    "bf16": {
        (12, 32): (16, 4, 4, 1, 4),
    },
    "b8": {
        (12, 44): (16, 4, 4, 4, 1), (44, 12): (16, 11, 2, 4, 1),
        (12, 32): (16, 4, 4, 1, 4),
    },
}
#: Blackhole-only (12x10) HiFi2 overrides that preserve or widen K_block (strictly higher precision).
_BLOCK_TR_BH_H2 = {
    "bf16": {
        (44, 12): (8, 22, 2, 2, 2),  # 2.795 -> 2.638 ms; K_block 11 -> 22
    },
    "b8": {
        (12, 44): (16, 4, 4, 4, 1), (44, 12): (16, 11, 2, 4, 1),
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
            or getattr(x, "is_sharded", lambda: False)() or getattr(w, "is_sharded", lambda: False)()):
        return None
    bf16 = dts == (ttnn.bfloat16, ttnn.bfloat16)
    from .tenstorrent import COMPUTE_GRID_MAIN, _mm_core_coord, lever
    has_tr = lever("pair_mm_tr")
    tr = _BLOCK_TR["bf16" if bf16 else "b8"] if has_tr else {}
    table = {**_BLOCK, **tr} if bf16 else tr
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
        ok_kw = pc is None or (hasattr(pc, "fused_activation") and pc.fused_activation is None)
    if ok_kw and armed():
        out = matmul(x, w, bias, compute_kernel_config, dtype,
                     memory_config=kw.get("memory_config"), activation=activation)
        if out is not None:
            return out
    return linear(x, w, bias=bias, activation=activation, compute_kernel_config=compute_kernel_config,
                  dtype=dtype, core_grid=core_grid, **kw)


def or_wres_linear(linear, x, w, bias=None, *, activation=None, compute_kernel_config=None,
                   dtype=None, core_grid=None, **kw):
    """``linear(x, w, ...)`` with `wres_matmul` asked whenever `PAIR_WRES_MM` is enabled.

    Used by the untaped backward/recompute shim (`_PAIR_MM_SHIM`), where `trunk.forward()`'s
    `lever("pair_mm")` scope has already closed so `armed()` is False, yet `wres_matmul`'s
    explicit Blackhole pair-shape table `(Mt>=2048, Kt/Nt in _WRES_PLANS_BH)` remains safe
    and exact (matching `autograd._mmvjp_dx`).
    """
    ok_kw = set(kw) <= {"memory_config", "program_config"}
    if ok_kw and "program_config" in kw:
        pc = kw["program_config"]
        ok_kw = pc is None or getattr(pc, "fused_activation", None) is None
    if ok_kw and PAIR_WRES_MM:
        out = wres_matmul(
            x, w, bias=bias, activation=activation,
            compute_kernel_config=compute_kernel_config, dtype=dtype,
            transpose_b=False, memory_config=kw.get("memory_config"),
        )
        if out is not None:
            STATS[0] += 1
            return out
    return or_linear(linear, x, w, bias=bias, activation=activation,
                     compute_kernel_config=compute_kernel_config, dtype=dtype,
                     core_grid=core_grid, **kw)


def _relu_activation(act) -> bool:
    """True when `act` is a plain ReLU (str `"relu"` or `ttnn.UnaryWithParam(RELU)`)."""
    if act is None:
        return False
    if isinstance(act, str):
        return act == "relu"
    op_type = getattr(act, "op_type", None)
    if op_type == ttnn.UnaryOpType.RELU:
        params = getattr(act, "params", None)
        return not params
    return False


def or_minimal_matmul(shipped, *args, **kwargs):
    """``experimental.minimal_matmul`` with `wres_matmul` asked first when `pair_mm` is armed.

    Covers untaped checkpoint forwards (`no_grad`), `PairTransition`, and `trimul_in_proj_gout_pg`
    so first-forward, recompute, and backward execute the weight-resident full-K fp32-DST kernel.
    """
    if (armed() or PAIR_WRES_MM) and kwargs.get("chunks") is None:
        act_raw = kwargs.get("fused_activation")
        if act_raw is None or _relu_activation(act_raw):
            x = args[0] if args else kwargs.get("input_tensor")
            w = args[1] if len(args) > 1 else kwargs.get("weight_tensor")
            if x is not None and w is not None:
                out = wres_matmul(
                    x, w,
                    bias=kwargs.get("bias_tensor"),
                    activation=("relu" if act_raw is not None else None),
                    compute_kernel_config=kwargs.get("compute_kernel_config"),
                    dtype=kwargs.get("dtype"),
                    transpose_b=False,
                    memory_config=kwargs.get("memory_config"),
                )
                if out is not None:
                    STATS[0] += 1
                    return out
    return shipped(*args, **kwargs)


# ---------------------------------------------------------------------------
# Weight-resident 2D-multicast pair GEMM (`pair_wres_mm`, Blackhole 12x10)
# ---------------------------------------------------------------------------

PAIR_WRES_MM = env_flag("TT_BIO_PAIR_WRES_MM", True)
_PAIR_WRES_DIR = Path(__file__).resolve().parent / "kernels" / "pair_wres_mm"
WRES_STATS = {"served": 0}
_WRES_CACHE: dict = {}
_WRES_ADDR_MODE: str | None = None

#: Verified Blackhole 12x10 weight-resident plans:
#:   (Kt, Nt, transpose_b, is_h2) -> (n_groups, group_w, M_blk, sub_h, sub_w, n_senders, push_per_sub)
#: Swept on BH Galaxy (1350 MHz, M=262144, float64 cos >= 0.999994 H2 / >= 0.9999985 H4):
#:   (12, 44) fwd: 4.945 -> 2.946 ms H4 (rows dual-NOC), 4.534 -> 2.560 ms H2 (367 GB/s)
#:   (44, 12) dX:  3.952 -> 2.397 ms H4 (2x6 groups dual-NOC, 392 GB/s / 118 TF/s), 2.313 ms H2 (406 GB/s)
#:   (12, 24) f/d: 2.571 -> 1.845 ms H4 (fused bias+ReLU in fp32 DST), 1.785 ms H2
#:   (24, 12) f/d: 2.482 -> 1.859 ms H4 (2x6 groups dual-NOC, fused bias), 1.799 ms H2
#:   (8,  12) fwd: 1.072 -> 0.853 ms H4 (394 GB/s), 1.096 -> 0.921 ms H2
#:   (12,  8) dX:  1.112 -> 0.934 ms H4, 1.027 -> 0.880 ms H2
#:   (12, 12) f/d: 1.379 -> 1.147 ms H4 (2x6 groups dual-NOC), 1.273 -> 1.035 ms H2
_WRES_PLANS_BH = {
    (12, 44, False, False): (1, 11,  4, 1, 4, 1, 0),
    (12, 44, False, True):  (1, 11,  8, 1, 4, 2, 0),
    (44, 12, True,  False): (2,  6,  2, 2, 2, 2, 0),
    (44, 12, True,  True):  (2,  6,  2, 2, 2, 2, 0),
    (44, 12, False, False): (2,  6,  2, 2, 2, 2, 0),
    (44, 12, False, True):  (2,  6,  2, 2, 2, 2, 0),
    (12, 24, False, False): (1, 12,  8, 2, 2, 1, 0),
    (12, 24, False, True):  (1, 12,  8, 2, 2, 1, 0),
    (12, 24, True,  False): (1, 12,  8, 2, 2, 1, 0),
    (12, 24, True,  True):  (1, 12,  8, 2, 2, 1, 0),
    (24, 12, False, False): (2,  6,  8, 2, 2, 2, 0),
    (24, 12, False, True):  (2,  6,  8, 2, 2, 2, 0),
    (24, 12, True,  False): (2,  6,  8, 2, 2, 2, 0),
    (24, 12, True,  True):  (2,  6,  8, 2, 2, 2, 0),
    (8,  12, False, False): (1, 12, 16, 4, 1, 2, 0),
    (8,  12, False, True):  (4,  3,  8, 1, 4, 1, 0),
    (12,  8, True,  False): (6,  2,  8, 1, 4, 1, 0),
    (12,  8, True,  True):  (6,  2,  8, 2, 2, 1, 0),
    (12, 12, False, False): (2,  6,  8, 2, 2, 2, 0),
    (12, 12, False, True):  (4,  3,  8, 1, 4, 1, 0),
    (12, 12, True,  False): (2,  6,  8, 2, 2, 2, 0),
    (12, 12, True,  True):  (4,  3,  8, 1, 4, 1, 0),
}

#: Dual-NOC split strategy for `_WRES_PLANS_BH` keys (`"rows"` alternates NOC0/NOC1 by y-row;
#: `"groups"` alternates NOC0/NOC1 by M-split column group so both NOC rings carry reader traffic).
_WRES_DUAL_NOC_BH = {
    (12, 44, False, False): "rows",
    (12, 44, False, True):  "rows",
    (44, 12, True,  False): "groups",
    (44, 12, True,  True):  "groups",
    (44, 12, False, False): "groups",
    (44, 12, False, True):  "groups",
    (24, 12, False, False): "groups",
    (24, 12, False, True):  "groups",
    (24, 12, True,  False): "groups",
    (24, 12, True,  True):  "groups",
    (12, 12, False, False): "groups",
    (12, 12, True,  False): "groups",
}


def clear_wres_cache() -> None:
    """Drop cached `pair_wres_mm` ProgramDescriptors (e.g. between device reopenings in tests)."""
    _WRES_CACHE.clear()


def _wres_dev_key(device) -> tuple:
    try:
        did = device.id()
        if callable(did):
            did = did()
        return (id(device), int(did))
    except Exception:
        return (id(device), str(device))


def _wres_probe_addr_mode(pd, n_r: int) -> str:
    global _WRES_ADDR_MODE
    if _WRES_ADDR_MODE is not None:
        return _WRES_ADDR_MODE
    try:
        pd.kernels[0].common_runtime_args = [0] * n_r
        pd.kernels[1].common_runtime_args = [0]
        _WRES_ADDR_MODE = "in_place" if len(pd.kernels[0].common_runtime_args) == n_r else "rebuild"
    except Exception:
        _WRES_ADDR_MODE = "rebuild"
    return _WRES_ADDR_MODE


def _bias_ok(bias, N: int) -> bool:
    if bias is None:
        return True
    if (bias.dtype != ttnn.bfloat16 or bias.layout != ttnn.TILE_LAYOUT
            or bias.is_sharded()
            or bias.memory_config().buffer_type != ttnn.BufferType.DRAM):
        return False
    bs = [int(d) for d in bias.shape]
    if not bs or bs[-1] != N:
        return False
    return all(d == 1 for d in bs[:-1])


def _build_pair_wres(x, w, bias, out, Mt: int, Kt: int, Nt: int, tr_b: bool, fid,
                     n_groups: int, group_w: int, M_blk: int, sub_h: int, sub_w: int,
                     n_senders: int, push_per_sub: int, dual_noc: str,
                     fuse_relu: bool, device):
    cg = device.compute_with_storage_grid_size()
    gx, gy = int(cg.x), int(cg.y)
    gx_used = n_groups * group_w
    pn = Nt // group_w
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx_used - 1, gy - 1))])

    if dual_noc == "rows":
        cr_a = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(gx_used - 1, y)) for y in range(0, gy, 2)]
        )
        cr_b = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(gx_used - 1, y)) for y in range(1, gy, 2)]
        )
    elif dual_noc == "groups" and n_groups >= 2:
        crs_a, crs_b = [], []
        for gr in range(n_groups):
            cr = ttnn.CoreRange(ttnn.CoreCoord(gr * group_w, 0), ttnn.CoreCoord((gr + 1) * group_w - 1, gy - 1))
            (crs_a if gr % 2 == 0 else crs_b).append(cr)
        cr_a, cr_b = ttnn.CoreRangeSet(crs_a), ttnn.CoreRangeSet(crs_b)
    else:
        cr_a, cr_b = core_grid, None

    phys = {}
    for cx in range(gx_used):
        for cy in range(gy):
            p = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
            phys[(cx, cy)] = (int(p.x), int(p.y))

    n_rows = n_groups * gy
    total_mb = Mt // M_blk
    n_rx = group_w - 1

    r_rt_a, r_rt_b = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    w_rt_a, w_rt_b = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    for gr in range(n_groups):
        c0, c1 = gr * group_w, (gr + 1) * group_w - 1
        for y in range(gy):
            rid = gr * gy + y
            mb_s = (rid * total_mb) // n_rows
            mb_e = ((rid + 1) * total_mb) // n_rows
            n_mb = mb_e - mb_s
            sender_coords = []
            for s in range(n_senders):
                sx, sy = phys[(c0 + s, y)]
                sender_coords.extend((sx, sy))
            if group_w == 1:
                mx0, my0 = phys[(c0, y)]
                mx1, my1 = mx0, my0
            elif n_senders == 1:
                mx0, my0 = phys[(c0 + 1, y)]
                mx1, my1 = phys[(c1, y)]
            else:
                mx0, my0 = phys[(c0, y)]
                mx1, my1 = phys[(c1, y)]
            in_b = cr_b is not None and (
                (dual_noc == "rows" and y % 2 == 1)
                or (dual_noc == "groups" and gr % 2 == 1)
            )
            for c in range(group_w):
                cx = c0 + c
                my_sender = c if c < n_senders else 0xFFFFFFFF
                n_start = c * pn
                ra = [n_start, mb_s, n_mb, my_sender, n_rx, mx0, my0, mx1, my1, *sender_coords]
                wa = [n_start, mb_s, n_mb]
                if in_b:
                    r_rt_b[cx][y] = ra
                    w_rt_b[cx][y] = wa
                else:
                    r_rt_a[cx][y] = ra
                    w_rt_a[cx][y] = wa
                compute_rt[cx][y] = [n_mb]

    tb = 2048  # bf16 32x32 tile
    has_bias = int(bias is not None)

    def _mk_cb(idx: int, n_tiles: int):
        return ttnn.CBDescriptor(
            total_size=n_tiles * tb,
            core_ranges=core_grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=tb)],
        )

    out_cb_tiles = (4 * sub_h * sub_w) if push_per_sub else (2 * M_blk * pn)
    cbs = [
        _mk_cb(0, 2 * M_blk * Kt),    # cb_in0 (double-buffered M_blk x Kt)
        _mk_cb(1, Kt * pn),           # cb_in1 (weight slice resident in L1)
        _mk_cb(16, out_cb_tiles),     # cb_out (double-buffered M_blk x pn or streaming subblocks)
    ]
    if has_bias:
        cbs.append(_mk_cb(2, pn))     # cb_bias (resident broadcast bias slice)
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=0) for i in range(2 * n_senders)]

    x_ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    b_ct = list(ttnn.TensorAccessorArgs(bias).get_compile_time_args()) if has_bias else w_ct
    y_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    r_ct = [Kt, Nt, pn, M_blk, tb, tb, int(tr_b), n_senders, has_bias] + x_ct + w_ct + b_ct
    w_ct_args = [Nt, pn, M_blk, sub_h, sub_w, tb, push_per_sub] + y_ct
    c_ct_args = [Kt, pn, M_blk, sub_h, sub_w, int(tr_b), push_per_sub, has_bias, int(bool(fuse_relu))]
    r_common_init = [0, 0, 0] if has_bias else [0, 0]

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(_PAIR_WRES_DIR / "reader_in0_w.cpp"),
            source_type=src,
            core_ranges=cr_a,
            compile_time_args=r_ct,
            runtime_args=r_rt_a,
            common_runtime_args=list(r_common_init),
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(_PAIR_WRES_DIR / "writer_out.cpp"),
            source_type=src,
            core_ranges=cr_a,
            compile_time_args=w_ct_args,
            runtime_args=w_rt_a,
            common_runtime_args=[0],
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    r_idxs, w_idxs = [0], [1]
    if cr_b is not None:
        r_idxs.append(len(kernels))
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=str(_PAIR_WRES_DIR / "reader_in0_w.cpp"),
            source_type=src,
            core_ranges=cr_b,
            compile_time_args=r_ct,
            runtime_args=r_rt_b,
            common_runtime_args=list(r_common_init),
            config=ttnn.WriterConfigDescriptor(),
        ))
        w_idxs.append(len(kernels))
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=str(_PAIR_WRES_DIR / "writer_out.cpp"),
            source_type=src,
            core_ranges=cr_b,
            compile_time_args=w_ct_args,
            runtime_args=w_rt_b,
            common_runtime_args=[0],
            config=ttnn.ReaderConfigDescriptor(),
        ))
    kernels.append(ttnn.KernelDescriptor(
        kernel_source=str(_PAIR_WRES_DIR / "compute.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=c_ct_args,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True,
        ),
    ))
    pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    _wres_probe_addr_mode(pd, len(r_common_init))
    return {"pd": pd, "kernels": kernels, "r_idxs": r_idxs, "w_idxs": w_idxs, "cbs": cbs, "sems": sems}


def wres_matmul(x, w, bias=None, activation=None, compute_kernel_config=None, dtype=None,
                transpose_b: bool = False, memory_config=None):
    """Weight-resident 2D-multicast `act(x @ op(w) (+ bias))` on Blackhole 12x10, or None."""
    if not PAIR_WRES_MM:
        return None
    ag = sys.modules.get(f"{__package__}.autograd")
    if ag is not None and (isinstance(x, ag.Tensor) or isinstance(w, ag.Tensor)
                           or (bias is not None and isinstance(bias, ag.Tensor))):
        return None
    if activation is not None and not _relu_activation(activation):
        return None
    if (x.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat16 or dtype not in (None, ttnn.bfloat16)
            or x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT
            or len(w.shape) != 2
            or getattr(x, "is_sharded", lambda: False)() or getattr(w, "is_sharded", lambda: False)()):
        return None
    if memory_config is not None and memory_config.buffer_type != ttnn.BufferType.DRAM:
        return None
    mf = getattr(ttnn, "MathFidelity", None)
    if mf is None:
        return None
    fid = (getattr(compute_kernel_config, "math_fidelity", None)
           if compute_kernel_config is not None else mf.HiFi4)
    if fid not in (mf.HiFi4, mf.HiFi2):
        return None
    is_h2 = (fid == mf.HiFi2)
    shape = [int(d) for d in x.shape]
    if len(shape) < 2 or shape[-2] % 32 != 0:
        return None
    K, N = (int(w.shape[1]), int(w.shape[0])) if transpose_b else (int(w.shape[0]), int(w.shape[1]))
    if shape[-1] != K or K % 32 != 0 or N % 32 != 0:
        return None
    if not _bias_ok(bias, N):
        return None
    rows = 1
    for d in shape[:-1]:
        rows *= d
    if rows < 65536 or rows % 32 != 0:
        return None
    Mt, Kt, Nt = rows // 32, K // 32, N // 32
    plan_key = (Kt, Nt, bool(transpose_b), is_h2)
    plan = _WRES_PLANS_BH.get(plan_key)
    if plan is None:
        return None
    device = x.device()
    cg = device.compute_with_storage_grid_size()
    gx, gy = int(cg.x), int(cg.y)
    n_groups, group_w, M_blk, sub_h, sub_w, n_senders, push_per_sub = plan
    dual_noc = _WRES_DUAL_NOC_BH.get(plan_key, "")
    if gx < n_groups * group_w or gy < 10:
        return None
    if Mt % M_blk != 0 or (Mt // M_blk) < n_groups * gy:
        return None
    has_bias = bias is not None
    fuse_relu = activation is not None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([*shape[:-1], N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    key = (
        _wres_dev_key(device), Mt, Kt, Nt, bool(transpose_b), fid,
        n_groups, group_w, M_blk, sub_h, sub_w, n_senders, push_per_sub,
        dual_noc, has_bias, fuse_relu, gx, gy,
    )
    entry = _WRES_CACHE.get(key)
    if entry is None:
        entry = _WRES_CACHE[key] = _build_pair_wres(
            x, w, bias, out, Mt, Kt, Nt, bool(transpose_b), fid,
            n_groups, group_w, M_blk, sub_h, sub_w, n_senders, push_per_sub,
            dual_noc, fuse_relu, device,
        )
    common_r = [x.buffer_address(), w.buffer_address(), bias.buffer_address()] if has_bias else [x.buffer_address(), w.buffer_address()]
    common_w = [out.buffer_address()]
    if _WRES_ADDR_MODE == "in_place":
        pd = entry["pd"]
        for ri in entry["r_idxs"]:
            pd.kernels[ri].common_runtime_args = common_r
        for wi in entry["w_idxs"]:
            pd.kernels[wi].common_runtime_args = common_w
    else:
        kernels = entry["kernels"]
        for ri in entry["r_idxs"]:
            kernels[ri].common_runtime_args = common_r
        for wi in entry["w_idxs"]:
            kernels[wi].common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(
            kernels=kernels, semaphores=entry["sems"], cbs=entry["cbs"],
        )
    io = [x, w, bias, out] if has_bias else [x, w, out]
    ttnn.generic_op(io, pd)
    WRES_STATS["served"] += 1
    return out


#: Activations minimal_matmul applies at pack, on the fp32 DST. ReLU only: it is a sign test, so
#: relu(round(v)) == round(relu(v)) and fusing it moves no bit against a separate relu.
_ACTIVATIONS = {"relu": ttnn.UnaryOpType.RELU}


def matmul(x, w, bias=None, compute_kernel_config=None, dtype=None, transpose_b: bool = False,
           memory_config=None, activation=None):
    """``act(x @ op(w) (+ bias))`` on `pair_wres_mm` / `minimal_matmul`, DRAM out, or None."""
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
    out = wres_matmul(x, w, bias=bias, activation=activation,
                      compute_kernel_config=compute_kernel_config, dtype=dtype,
                      transpose_b=transpose_b, memory_config=memory_config)
    if out is not None:
        STATS[0] += 1
        return out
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
