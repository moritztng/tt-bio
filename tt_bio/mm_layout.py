"""A core grid for the batched matmuls that ask ttnn for no plan at all.

`bcx-p10-mmlay` ranked a BindCraft 2 gradient round's 8968 matmul calls by shape and placement
rather than by op name, and the split was clean. 98.2 % of the family's seconds runs
DRAM/bf16/TILE/INTERLEAVED on every operand, none of it is compute-bound, and the shapes that
already carry a `program_config` are within a few per cent of the best plan available to them.
The slow ones are the calls that hand `ttnn.matmul` a batched operand and nothing else: ttnn's
default planner spreads a rank-3 batch badly, and supplying any core grid at all fixes it.

Measured on pc card 0 (p150a, AICLK 1350), each point the model's OWN captured call with one
thing changed, median of 25 warm reps, PCC 1.000000 against the baseline's answer
(`perf/bcx_p10_mmlay/out/micro_grid.json`):

    batch x M x K x N   issued by               no plan     8x8 grid   speedup
    288x32x768x256 tb   MSA column attention     2.6403 ms   0.1842 ms   14.34x
    288x32x256x256 tb   MSA column attention     0.8965      0.1008       8.89x
    128x288x288x288     triangle multiplication  0.8520      0.1880       4.53x
    288x128x32x288      outer product mean       0.4843      0.1591       3.04x

The grid is flat over its own range -- 8x8, 8x13, 10x8 and 10x13 are within 5 % of each other on
every one of those shapes -- so this picks one side length rather than a per-shape table, and
the table would be worth 0.4 % more.

It is deliberately narrow, because the same sweep measured the other direction. A core grid on a
BATCH-1 matmul is worth 1.00-1.04x where it helps and 0.74x where it hurts: 1x82944x512x128
loses 26 % at its best grid. Those calls keep ttnn's planner, and the gate below is the batch.

`ttnn.matmul(core_grid=...)` selects a different program factory, one that derives
`in0_block_w = 1`, so this is not a narrowing of a tuned config -- it is the plan a call that
had none. Anything that already carries a `program_config` or a `core_grid` is left alone.
"""

from __future__ import annotations

import collections
from functools import lru_cache
from pathlib import Path

import ttnn

from .envflags import env_flag, env_int

#: Custom C++ split-K 2D-multicast dW = A^T @ B kernel (handles mixed bfloat8_b/bfloat16 cleanly
#: and beats DW_2D on tall-M/wide-N Blackhole shapes).
DW_SPLITK = env_flag("TT_BIO_DW_SPLITK", True)
#: Symmetric swap (B^T @ A)^T via DW_2D + transpose for Mt > Nt (incl. narrow PairBias Nt=1).
DW_SWAP = env_flag("TT_BIO_DW_SWAP", True)
DW_SPLITK_REACH: collections.Counter = collections.Counter()
DW_SWAP_REACH: collections.Counter = collections.Counter()

_DW_SPLITK_DIR = Path(__file__).resolve().parent / "kernels" / "dw_splitk"
_DW_SPLITK_CACHE: dict = {}
_DW_ADDR_MODE: str | None = None

#: Release-gated, default OFF. It moves a reassociation (bf16 max abs deviation 2.0e-3 on the
#: widest shape, PCC 1.000000) and has not been through a release gate.
MM_LAYOUT = env_flag("TT_BIO_MM_LAYOUT", False)

#: Side length of the grid handed to a plan-less batched matmul, clamped to the device's own
#: compute grid. 8 is the measured best over the six shape classes the round issues.
MM_LAYOUT_SIDE = env_int("TT_BIO_MM_LAYOUT_GRID", 8)

#: Reach, so an A/B can tell a lever that did nothing from one that did not pay. `served` is a
#: call that got a grid it did not have; every `declined:*` is a call this site saw and left
#: alone, named by the reason. A round with served == 0 measured nothing.
REACH: collections.Counter = collections.Counter()


@lru_cache(maxsize=None)
def _grid(gx: int, gy: int) -> ttnn.CoreGrid:
    return ttnn.CoreGrid(y=min(MM_LAYOUT_SIDE, gy), x=min(MM_LAYOUT_SIDE, gx))


def _device_grid() -> tuple:
    # Imported here, not at module scope: `tenstorrent` imports half the package, and it is
    # what reads the real grid off the device at open time, so by the time a matmul runs this
    # is the measured grid and not the import-time guess.
    from .tenstorrent import COMPUTE_GRID_MAIN
    return COMPUTE_GRID_MAIN


def _batch(t) -> int:
    n = 1
    for d in tuple(t.shape)[:-2]:
        n *= int(d)
    return n


def _dram_interleaved(t) -> bool:
    try:
        mc = t.memory_config()
    except Exception:                                                         # noqa: BLE001
        return False
    return (mc.buffer_type == ttnn.BufferType.DRAM
            and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)


#: B2 (r4t-bwd / r4t-perf): explicit 2D multicast program_config for long-K `transpose_a=True`
#: bf16->fp32 weight gradients (`[K, M]^T @ [K, N]`, `K >= 8192`, `32 < Mt*Nt <= 1024`). Stock
#: ttnn.matmul plans those shapes onto 12-66 cores (6.8-30.8 TF/s); sizing the 2D grid to the
#: device compute grid with L1-safe `in0_block_w` hits 42-62 TF/s (1.96-6.52x) at equal or tighter
#: float64 rel_L2 with zero transpose and zero extra DRAM allocation.
DW_2D = env_flag("TT_BIO_DW_2D", True)
DW_2D_REACH: collections.Counter = collections.Counter()


def _pick_subblock(pm: int, pn: int, max_dst: int = 4) -> tuple[int, int]:
    best = (1, 1)
    for sh in range(1, min(pm, max_dst) + 1):
        if pm % sh:
            continue
        for sw in range(1, min(pn, max_dst // sh) + 1):
            if pn % sw:
                continue
            if sh * sw > best[0] * best[1]:
                best = (sh, sw)
    return best


#: Plan-less rank-4 batched matmuls (e.g. PairBiasAttention fp32 QK^T and PV) routed through
#: `autograd.bmm_program_config` when neither `program_config` nor `core_grid` was supplied.
#: Measured on Blackhole 1350 MHz: [4,12,256,256]@[4,12,256,64] fp32 0.327 -> 0.059 ms (5.54x),
#: float64 cos=0.9999998.
BMM_PLAN = env_flag("TT_BIO_BMM_PLAN", True)
BMM_PLAN_REACH: collections.Counter = collections.Counter()


@lru_cache(maxsize=None)
def _dw_2d_config(Mt: int, Nt: int, Kt: int, gx_dev: int, gy_dev: int):
    """Device-adaptive 2D multicast config for `[K, M]^T @ [K, N]` bf16/bfp8->fp32."""
    # Swept on Blackhole 12x10 (1350 MHz): for TriMul in_proj dW (Mt=12, Nt=32), 8x6 (pm=2, pn=4,
    # tr_m=False) doubles in1 reuse per core and avoids transpose_mcast, running 1.033 vs 1.323 ms
    # (1.28x faster, float64 cos=0.9999999).
    if Mt == 12 and Nt == 32 and gx_dev >= 8 and gy_dev >= 6 and Kt % 32 == 0:
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(8, 6), in0_block_w=32,
            out_subblock_h=1, out_subblock_w=4, out_block_h=2, out_block_w=4,
            per_core_M=2, per_core_N=4, transpose_mcast=False, fused_activation=None)
    best_key, best_cfg = None, None
    bh = gx_dev >= 12
    # On Blackhole (gx_dev >= 12, L1 bank 1.46 MB), allow in0_block_w=64 when transpose_a's
    # 4x in0 + 2x in1 + fp32 output CBs fit safely under 1.35 MB (checked to the byte on BH).
    bw_cands = (64, 32, 16, 8, 4, 2, 1) if bh else (32, 16, 8, 4, 2, 1)
    cb_cap = 1_350_000 if bh else 950_000
    for tr_m in (False, True):
        gx_max, gy_max = (gy_dev, gx_dev) if tr_m else (gx_dev, gy_dev)
        gy = min(Mt, gy_max)
        gx = min(Nt, gx_max)
        pm = -(-Mt // gy)
        pn = -(-Nt // gx)
        gy = -(-Mt // pm)
        gx = -(-Nt // pn)
        sh, sw = _pick_subblock(pm, pn, 4)
        # On Blackhole, tall per-core in0 (pm >= 3) stalls DRAM/NoC reads above in0_block_w=16
        # (24x12 dW at K=262144: bw=16 2.57 ms vs bw=32 2.85 ms, float64 cos=0.9999999).
        bw_cap = 16 if (bh and pm >= 3) else 64
        bw = 0
        for cand in bw_cands:
            if cand > bw_cap or Kt % cand:
                continue
            # transpose_a=True double-buffers in0 twice (4x) + 2x in1 + fp32 output CB
            cb_bytes = (4 * pm * cand + 2 * pn * cand) * 2048 + pm * pn * 4096
            if cb_bytes <= cb_cap:
                bw = cand
                break
        if not bw:
            continue
        # On Blackhole (12x10), transpose_mcast=True on transpose_a=True dW is 1.28-1.51x slower
        # across all RFD4 pair shapes even with more cores (12x24: 72c tr=0 2.466 ms vs 96c tr=1
        # 3.734 ms; 12x12: 1.538 vs 2.297 ms; 12x32: 4.110 vs 5.281 ms), so prefer tr_m=False first.
        key = (not tr_m, gx * gy, bw) if bh else (gx * gy, bw, -int(tr_m))
        if best_key is None or key > best_key:
            best_key = key
            cg = (gy, gx) if tr_m else (gx, gy)
            best_cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=cg, in0_block_w=bw,
                out_subblock_h=sh, out_subblock_w=sw, out_block_h=pm, out_block_w=pn,
                per_core_M=pm, per_core_N=pn, transpose_mcast=tr_m, fused_activation=None)
    return best_cfg


def _dw_tile_dims(a, b):
    """Return `(K, M, N, Kt, Mt, Nt)` if `a^T @ b` is a 2-D tile/narrow-padded dW candidate, else None."""
    if len(a.shape) != 2 or len(b.shape) != 2:
        return None
    if a.layout != ttnn.TILE_LAYOUT or b.layout != ttnn.TILE_LAYOUT:
        return None
    K, M = int(a.shape[0]), int(a.shape[1])
    Kb, N = int(b.shape[0]), int(b.shape[1])
    if K != Kb or K % 32 or M <= 0 or N <= 0:
        return None
    narrow = min(M, N) < 32 and max(M, N) % 32 == 0
    if (M % 32 or N % 32) and not narrow:
        return None
    Kt, Mt, Nt = K // 32, -(-M // 32), -(-N // 32)
    return (K, M, N, Kt, Mt, Nt)


def dw_2d_eligible(a, b, *, dtype=None) -> bool:
    """True when `DW_2D` will serve `a^T @ b` (no transpose, no extra DRAM)."""
    if not DW_2D or (dtype is not None and dtype != ttnn.float32):
        return False
    try:
        if (len(a.shape) != 2 or len(b.shape) != 2
                or a.dtype != b.dtype or a.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
                or a.layout != ttnn.TILE_LAYOUT or b.layout != ttnn.TILE_LAYOUT):
            return False
        K, M = int(a.shape[0]), int(a.shape[1])
        Kb, N = int(b.shape[0]), int(b.shape[1])
        if K != Kb or K % 32 or M % 32 or N % 32:
            return False
        Kt, Mt, Nt = K // 32, M // 32, N // 32
        if Kt < 32 or Mt < 4 or Nt < 4 or Mt * Nt <= 32 or Mt * Nt > 1024:
            return False
        return _dram_interleaved(a) and _dram_interleaved(b)
    except Exception:  # noqa: BLE001
        return False


def _dw_2d_plan(a, b, kw: dict) -> dict:
    if not DW_2D or not kw.get("transpose_a") or kw.get("transpose_b"):
        return kw
    if kw.get("program_config") is not None or kw.get("config") is not None or kw.get("core_grid") is not None:
        return kw
    if kw.get("dtype") != ttnn.float32:
        return kw
    try:
        if (len(a.shape) != 2 or len(b.shape) != 2
                or a.dtype != b.dtype or a.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
                or a.layout != ttnn.TILE_LAYOUT or b.layout != ttnn.TILE_LAYOUT):
            return kw
        K, M = int(a.shape[0]), int(a.shape[1])
        Kb, N = int(b.shape[0]), int(b.shape[1])
        if K != Kb or K % 32 or M % 32 or N % 32:
            return kw
        Kt, Mt, Nt = K // 32, M // 32, N // 32
        if Kt < 32 or Mt < 4 or Nt < 4 or Mt * Nt <= 32 or Mt * Nt > 1024:
            return kw
        if not (_dram_interleaved(a) and _dram_interleaved(b)):
            DW_2D_REACH["declined: not DRAM interleaved"] += 1
            return kw
        gx, gy = _device_grid()
        cfg = _dw_2d_config(Mt, Nt, Kt, int(gx), int(gy))
    except Exception:  # noqa: BLE001
        DW_2D_REACH["declined: error"] += 1
        return kw
    if cfg is None:
        DW_2D_REACH["declined: no config"] += 1
        return kw
    DW_2D_REACH["served"] += 1
    return {**kw, "program_config": cfg}


def clear_dw_splitk_cache() -> None:
    """Drop cached split-K `ProgramDescriptor`s (e.g. after closing/reopening a device)."""
    _DW_SPLITK_CACHE.clear()


def _dw_dev_key(device) -> tuple:
    try:
        if hasattr(device, "get_device_ids"):
            return ("mesh", tuple(int(x) for x in device.get_device_ids()))
        if hasattr(device, "id"):
            return ("dev", int(device.id()))
    except Exception:  # noqa: BLE001
        pass
    return ("obj", id(device))


def _dw_probe_addr_mode(pd) -> str:
    global _DW_ADDR_MODE
    if _DW_ADDR_MODE is None:
        old = list(pd.kernels[0].common_runtime_args)
        probe = 0xABCD1234
        test = list(old)
        test[0] = probe
        pd.kernels[0].common_runtime_args = test
        _DW_ADDR_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )
        pd.kernels[0].common_runtime_args = old
    return _DW_ADDR_MODE


def _dw_tile_bytes(dtype) -> int:
    if dtype == ttnn.bfloat8_b:
        return 1088
    if dtype == ttnn.float32:
        return 4096
    return 2048


def _build_dw_splitk(a, b, out, fid, S: int, sub_x: int, sub_y: int, K_blk: int, device,
                     transpose_out: bool = False) -> dict:
    """Build and cache a `MeshTrace`-safe split-K 2D-multicast `ProgramDescriptor`."""
    Kt, Mt, Nt = int(a.shape[0]) // 32, int(a.shape[1]) // 32, int(b.shape[1]) // 32
    pm, pn = Mt // sub_x, Nt // sub_y
    sub_h, sub_w = _pick_subblock(pm, pn, 4)

    gx_used, gy_used = sub_x, S * sub_y
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx_used - 1, gy_used - 1))])

    phys = {}
    for x in range(gx_used):
        for y in range(gy_used):
            p = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            phys[(x, y)] = (int(p.x), int(p.y))

    k_blocks = Kt // K_blk
    base_kb, rem_kb = k_blocks // S, k_blocks % S

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for s in range(S):
        n_kb = base_kb + (1 if s < rem_kb else 0)
        k_blk_start = s * base_kb + min(s, rem_kb)
        y0, y1 = s * sub_y, (s + 1) * sub_y - 1
        x0, x1 = 0, sub_x - 1
        for c in range(sub_x):
            for r in range(sub_y):
                cx, cy = c, y0 + r
                m_tile_s, n_tile_s = c * pm, r * pn
                # Reader (in0 = A): top row of split reads A, col-mcasts down on NOC0
                is_s0 = 1 if r == 0 else 0
                n_rx0 = sub_y - 1 if is_s0 else 0
                mx0, my0 = phys[(cx, y0 + 1)] if sub_y > 1 else phys[(cx, cy)]
                mx1, my1 = phys[(cx, y1)]
                sx0, sy0 = phys[(cx, y0)]
                reader_rt[cx][cy] = [
                    m_tile_s, k_blk_start, n_kb, is_s0, n_rx0, mx0, my0, mx1, my1, sx0, sy0,
                ]
                # Writer (in1 = B): rightmost col of split reads B, row-mcasts left on NOC1
                is_s1 = 1 if c == sub_x - 1 else 0
                n_rx1 = sub_x - 1 if is_s1 else 0
                nx0, ny0 = phys[(x0, cy)]
                nx1, ny1 = phys[(x1 - 1, cy)] if sub_x > 1 else phys[(cx, cy)]
                sx1, sy1 = phys[(x1, cy)]
                rdx, rdy = phys[(c, r)]
                writer_rt[cx][cy] = [
                    m_tile_s, n_tile_s, k_blk_start, n_kb, is_s1, n_rx1,
                    nx0, ny0, nx1, ny1, sx1, sy1, s, rdx, rdy,
                ]
                compute_rt[cx][cy] = [n_kb, s]

    def _mk_cb(idx: int, n_tiles: int, dt):
        tb = _dw_tile_bytes(dt)
        return ttnn.CBDescriptor(
            total_size=n_tiles * tb,
            core_ranges=core_grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=tb)],
        )

    in0_tiles = pm * K_blk
    in1_tiles = K_blk * pn
    out_tiles = pm * pn
    in0_tb = _dw_tile_bytes(a.dtype)
    in1_tb = _dw_tile_bytes(b.dtype)
    out_tb = _dw_tile_bytes(ttnn.float32)
    cbs = [
        _mk_cb(0, 2 * in0_tiles, a.dtype),   # cb_in0_raw
        _mk_cb(1, in0_tiles, a.dtype),       # cb_in0 (transposed; synchronous inside TRISC)
        _mk_cb(2, 2 * in1_tiles, b.dtype),   # cb_in1
        _mk_cb(16, out_tiles, ttnn.float32), # cb_out (pushed once after final K/reduce)
        _mk_cb(24, out_tiles, ttnn.float32), # cb_interm (private L1 acc)
    ]
    if S > 1:
        cbs.append(_mk_cb(25, (S - 1) * out_tiles, ttnn.float32))  # cb_reduce
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=0) for i in range(5)]

    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    b_ct = list(ttnn.TensorAccessorArgs(b).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    tr_out = int(bool(transpose_out))

    reader = ttnn.KernelDescriptor(
        kernel_source=str(_DW_SPLITK_DIR / "reader_in0.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[Mt, pm, K_blk, in0_tb] + a_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(_DW_SPLITK_DIR / "writer_in1_out.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[Nt, pm, pn, K_blk, in1_tb, out_tb, S, sub_h, sub_w, Mt, tr_out] + b_ct + o_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(_DW_SPLITK_DIR / "compute.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[pm, pn, K_blk, sub_h, sub_w, S, tr_out],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True,
        ),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _dw_probe_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def _run_dw_splitk(a, b, fid, S: int, sub_x: int, sub_y: int, K_blk: int, transpose_out: bool = False):
    """Run cached split-K 2D-multicast `a^T @ b -> fp32 [M, N]` (or `[N, M]` when `transpose_out`)."""
    device = a.device()
    M, N = int(a.shape[1]), int(b.shape[1])
    Kt, Mt, Nt = int(a.shape[0]) // 32, M // 32, N // 32
    cg = device.compute_with_storage_grid_size()
    gx, gy = int(cg.x), int(cg.y)
    out_shape = [N, M] if transpose_out else [M, N]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    key = (_dw_dev_key(device), Mt, Nt, Kt, a.dtype, b.dtype, fid, S, sub_x, sub_y, K_blk, gx, gy, bool(transpose_out))
    entry = _DW_SPLITK_CACHE.get(key)
    if entry is None:
        entry = _DW_SPLITK_CACHE[key] = _build_dw_splitk(
            a, b, out, fid, S, sub_x, sub_y, K_blk, device, transpose_out=transpose_out,
        )
    common_r = [a.buffer_address()]
    common_w = [b.buffer_address(), out.buffer_address()]
    if _DW_ADDR_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, compute = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(
            kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"],
        )
    ttnn.generic_op([a, b, out], pd)
    DW_SPLITK_REACH["served"] += 1
    return out


#: Verified Blackhole 12x10 split-K plans: (Mt, Nt) -> (swap, S, sub_x, sub_y, K_blk)
#: where `swap=True` computes `(b^T @ a)^T` so the wider operand streams on BRISC/NOC0.
_DW_SPLITK_MIXED = {
    (24, 12): (False, 3, 12, 3, 32),  # 6.27 -> 1.34 ms (H2) / 1.53 ms (H4), zero NaN
    (12, 24): (True,  3, 12, 3, 32),
    (44, 12): (False, 3, 11, 3, 16),
    (12, 44): (True,  3, 11, 3, 16),
    (12, 12): (False, 5, 12, 2, 16),
    (8,  12): (True,  5, 12, 2, 16),
    (12,  8): (False, 5, 12, 2, 16),
}
_DW_SPLITK_BF16_H4 = {
    (12, 44): (True,  5, 11, 2, 8),   # 4.16 -> 2.63 ms (-1.53 ms/call, cos=0.999999)
    (24, 12): (False, 3, 12, 3, 16),  # 2.50 -> 1.52 ms (-0.98 ms/call, cos=0.999999)
    (12, 24): (True,  3, 12, 3, 16),  # 2.44 -> 1.52 ms (-0.92 ms/call, cos=0.999999)
    (12, 12): (False, 5, 12, 2, 32),  # 1.56 -> 1.10 ms (-0.45 ms/call, cos=0.999998)
    (8,  12): (True,  5, 12, 2, 16),  # 1.06 -> 0.87 ms (-0.19 ms/call)
    (12,  8): (False, 5, 12, 2, 16),  # 1.52 -> 0.81 ms (-0.70 ms/call)
}
_DW_SPLITK_BF16_H2 = {
    (12, 44): (True,  5, 11, 2, 8),   # 2.82 -> 2.44 ms (-0.38 ms/call)
    (24, 12): (False, 5, 12, 2, 16),  # 2.55 -> 1.62 ms (-0.93 ms/call)
    (12, 24): (True,  5, 12, 2, 16),  # 2.55 -> 1.64 ms (-0.91 ms/call)
    (12, 12): (False, 5, 12, 2, 16),  # 1.38 -> 1.02 ms (-0.36 ms/call)
    (8,  12): (True,  5, 12, 2, 16),  # 1.10 -> 0.86 ms (-0.24 ms/call)
    (12,  8): (False, 5, 12, 2, 16),  # 1.37 -> 0.79 ms (-0.58 ms/call)
}


def dw_matmul(a, b, compute_kernel_config=None):
    """Fast exact fp32 `a^T @ b` via custom split-K or symmetric swapped `DW_2D`, or None."""
    if not (DW_SPLITK or DW_SWAP):
        return None
    try:
        if a.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or b.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
            return None
        dims = _dw_tile_dims(a, b)
        if dims is None:
            return None
        _, M, N, Kt, Mt, Nt = dims
        if Kt < 2048 or not (_dram_interleaved(a) and _dram_interleaved(b)):
            return None
        cg = a.device().compute_with_storage_grid_size()
        gx, gy = int(cg.x), int(cg.y)
        if gx < 12 or gy < 10:
            return None
    except Exception:  # noqa: BLE001
        return None

    fid = getattr(compute_kernel_config, "math_fidelity", None) or ttnn.MathFidelity.HiFi4
    is_h2 = fid in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi)
    mixed = a.dtype != b.dtype

    # 1. Custom C++ split-K 2D-multicast kernel (fixes mixed b8/bf16 NaN and speeds tall/wide dW).
    if DW_SPLITK and M % 32 == 0 and N % 32 == 0:
        plan = None
        if mixed:
            plan = _DW_SPLITK_MIXED.get((Mt, Nt))
        elif a.dtype == ttnn.bfloat16:
            plan = (_DW_SPLITK_BF16_H2 if is_h2 else _DW_SPLITK_BF16_H4).get((Mt, Nt))
        if plan is not None:
            swap, S, sx, sy, kb = plan
            m_eff, n_eff = (Nt, Mt) if swap else (Mt, Nt)
            if (Kt % kb == 0 and (Kt // kb) >= S and sx <= gx and S * sy <= gy
                    and m_eff % sx == 0 and n_eff % sy == 0):
                if swap:
                    return _run_dw_splitk(b, a, fid, S, sx, sy, kb, transpose_out=True)
                return _run_dw_splitk(a, b, fid, S, sx, sy, kb)

    # 2. Symmetric swap `(b^T @ a)^T` via `DW_2D` + transpose when `Mt > Nt` (incl. narrow PairBias).
    if DW_SWAP and DW_2D and not mixed and Mt > Nt and Nt >= 1 and Mt * Nt <= 1024:
        cfg = _dw_2d_config(Nt, Mt, Kt, gx, gy)
        if cfg is not None:
            t = ttnn.matmul(
                b, a, transpose_a=True, dtype=ttnn.float32,
                compute_kernel_config=compute_kernel_config, program_config=cfg,
            )
            out = ttnn.transpose(t, -2, -1)
            ttnn.deallocate(t)
            DW_SWAP_REACH["served"] += 1
            return out

    return None


def _bmm_plan(a, b, kw: dict) -> dict:
    """Attach `autograd.bmm_program_config` to plan-less rank-4+ batched DRAM matmuls."""
    if not BMM_PLAN:
        return kw
    if kw.get("program_config") is not None or kw.get("config") is not None or kw.get("core_grid") is not None:
        return kw
    try:
        sa, sb = tuple(int(d) for d in a.shape), tuple(int(d) for d in b.shape)
        if len(sa) < 4 or len(sa) != len(sb) or sa[:-2] != sb[:-2]:
            return kw
        if a.layout != ttnn.TILE_LAYOUT or b.layout != ttnn.TILE_LAYOUT:
            return kw
        if not (_dram_interleaved(a) and _dram_interleaved(b)):
            return kw
        import sys as _sys
        _ag = _sys.modules.get("tt_bio.autograd")
        if _ag is None:
            return kw
        pcfg = _ag.bmm_program_config(
            a, b, bool(kw.get("transpose_a", False)), bool(kw.get("transpose_b", False)),
            dtype=kw.get("dtype"), compute_kernel_config=kw.get("compute_kernel_config"))
    except Exception:  # noqa: BLE001
        return kw
    if pcfg is None:
        return kw
    BMM_PLAN_REACH["served"] += 1
    return {**kw, "program_config": pcfg}


def plan(a, b, kw: dict) -> dict:
    """`kw` for `ttnn.matmul(a, b, **kw)`, with a core grid added where this lever applies.

    Returns `kw` itself when it does not, so an off arm pays one boolean.
    """
    kw = _dw_2d_plan(a, b, kw)
    kw = _bmm_plan(a, b, kw)
    if not MM_LAYOUT:
        return kw
    if kw.get("program_config") is not None or kw.get("config") is not None:
        REACH["declined: has a program config"] += 1
        return kw
    if kw.get("core_grid") is not None:
        REACH["declined: has a core grid"] += 1
        return kw
    try:
        if len(a.shape) < 3 or _batch(a) <= 1:
            # ttnn's planner is already at or near the best grid on a batch-1 matmul, and on
            # four of the round's shapes every grid in the sweep was worse than no grid.
            REACH["declined: not batched"] += 1
            return kw
        if not (_dram_interleaved(a) and _dram_interleaved(b)):
            REACH["declined: not DRAM interleaved"] += 1
            return kw
        gx, gy = _device_grid()
    except Exception:                                                         # noqa: BLE001
        REACH["declined: could not read the operands"] += 1
        return kw
    REACH["served"] += 1
    return {**kw, "core_grid": _grid(int(gx), int(gy))}


def reach() -> dict:
    """A snapshot of `REACH`, for a round boundary or a run stamp."""
    return dict(REACH)
