"""Fused 120-core Atom SWA gated output projection + residual kernel.

Computes:
    out = x + ga * (((merge_heads(ctx) * valid) * sigmoid(attn_in @ w_g)) @ w_o)

for B * NP x 128 Atom SWA blocks (H=4 heads, head_dim=32) with w_g[4,4] and w_o[4,4]
kept resident in L1 on every core. Eliminates merge_heads, valid mul, gate linear,
gate sigmoid, gate mul, out_proj linear, and residual addcmul (6 separate DRAM ops -> 1).
"""
from __future__ import annotations

from pathlib import Path
import ttnn

_KDIR = Path(__file__).parent / "kernels" / "atom_out"
_DT = 4
_WT = _DT * _DT  # 16 tiles (32 KB bf16 / 17 KB bfp8)


def _tile_bytes(dt) -> int:
    if dt == ttnn.bfloat16:
        return 2048
    if dt == ttnn.bfloat8_b:
        return 1088
    if dt == ttnn.float32:
        return 4096
    raise ValueError(f"unsupported dtype for atom_out_res: {dt}")


def atom_out_res(x, attn_in, ga, valid, ctx, w_g, w_o, ckc=None):
    """Return x + ga * (((merge(ctx) * valid) * sigmoid(attn_in @ w_g)) @ w_o), or None."""
    if x.layout != ttnn.TILE_LAYOUT or ctx.layout != ttnn.TILE_LAYOUT:
        return None
    if x.dtype != ttnn.bfloat16 or attn_in.dtype != ttnn.bfloat16 or ga.dtype != ttnn.bfloat16:
        return None
    if valid is None or valid.dtype != ttnn.bfloat16 or ctx.dtype != ttnn.bfloat16:
        return None
    if w_g.dtype != ttnn.bfloat16 or w_o.dtype != ttnn.bfloat16:
        return None
    B, N, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if D != 128 or N % 32 != 0:
        return None
    if tuple(int(s) for s in ctx.shape) != (B, 4, N, 32):
        return None
    if tuple(int(s) for s in w_g.shape) != (128, 128) or tuple(int(s) for s in w_o.shape) != (128, 128):
        return None
    if int(valid.shape[0]) != B or int(valid.shape[1]) != N:
        return None

    dev = x.device()
    nt = N // 32
    total_rows = B * nt
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    n_cores = min(gx * gy, total_rows)
    if n_cores <= 0:
        return None

    base_rows = total_rows // n_cores
    rem = total_rows % n_cores
    ranges = []
    r_args = []
    w_args = []
    cur = 0
    for idx in range(n_cores):
        cnt = base_rows + (1 if idx < rem else 0)
        cx, cy = idx % gx, idx // gx
        cr = ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy))
        ranges.append(cr)
        r_args.append((cr, [cur, cnt]))
        w_args.append((cr, [cur, cnt]))
        cur += cnt
    grid = ttnn.CoreRangeSet(ranges)

    out = ttnn.allocate_tensor_on_device(
        x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    bf16 = ttnn.bfloat16
    ts_bf = 2048
    cbs = [
        ttnn.CBDescriptor(total_size=_WT * _tile_bytes(w_g.dtype), core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=w_g.dtype, page_size=_tile_bytes(w_g.dtype))]),
        ttnn.CBDescriptor(total_size=_WT * _tile_bytes(w_o.dtype), core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=w_o.dtype, page_size=_tile_bytes(w_o.dtype))]),
        ttnn.CBDescriptor(total_size=2 * _DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=2 * _DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=2 * _DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=2 * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=5, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=2 * _DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=6, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=2 * _DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=_DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=17, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=_DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=18, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=_DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=19, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=_DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=20, data_format=bf16, page_size=ts_bf)]),
        ttnn.CBDescriptor(total_size=_DT * ts_bf, core_ranges=grid,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=21, data_format=bf16, page_size=ts_bf)]),
    ]

    r_cta = [nt]
    for t in (x, attn_in, ga, valid, ctx, w_g, w_o):
        r_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    w_cta = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    if ckc is None:
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=False
        )
    r_k = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=r_cta,
        common_runtime_args=[t.buffer_address() for t in (x, attn_in, ga, valid, ctx, w_g, w_o)],
        runtime_args=r_args,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
    )
    w_k = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=w_cta,
        common_runtime_args=[out.buffer_address()],
        runtime_args=w_args,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    c_k = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=[],
        runtime_args=[(cr, [cnt]) for cr, (_, cnt) in r_args],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ckc, 'math_fidelity', ttnn.MathFidelity.HiFi2),
            fp32_dest_acc_en=True,
                                    bfp8_pack_precise=False,
            math_approx_mode=False,
        ),
    )
    prog = ttnn.ProgramDescriptor(kernels=[r_k, w_k, c_k], semaphores=[], cbs=cbs)
    return ttnn.generic_op([x, attn_in, ga, valid, ctx, w_g, w_o, out], prog)
