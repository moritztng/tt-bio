"""Direct dual-RISC TILE-to-TILE row gather for RFD3 _pack_atoms_device and _unpack_atoms_device.

Replaces `to_layout(RM) + pad + reshape + embedding + reshape + to_layout(TILE)` with a single
zero-compute DRAM-to-DRAM face-row gather program (bit-exact to the ttnn chain).
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from . import core_split
from . import mm_generic as _MMG

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pack_atoms_tiled"
_HALF_TILE_B = 1024
_CACHE: dict = {}


def eligible(src, idx_rm) -> bool:
    if src.dtype != ttnn.bfloat16 or src.layout != ttnn.TILE_LAYOUT:
        return False
    if src.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    if src.memory_config().buffer_type != ttnn.BufferType.DRAM:
        return False
    if idx_rm.layout != ttnn.ROW_MAJOR_LAYOUT or idx_rm.dtype != ttnn.uint32:
        return False
    if idx_rm.memory_config().buffer_type != ttnn.BufferType.DRAM:
        return False
    return True


def _build(
    device,
    ct: int,
    out_row_mod: int,
    out_tiles_g: int,
    out_pad_g: int,
    src_row_mod: int,
    src_valid: int,
    src_pad_g: int,
    idx_total: int,
    num_rt_total: int,
    acc_args,
):
    g = device.compute_with_storage_grid_size()
    _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, num_rt_total, 0)

    def cb(idx, fmt, page_size, num_pages):
        return ttnn.CBDescriptor(
            total_size=page_size * num_pages,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_size)],
        )

    cbs = [
        cb(0, ttnn.bfloat16, _HALF_TILE_B, ct),
        cb(1, ttnn.bfloat16, _HALF_TILE_B, ct),
        cb(2, ttnn.uint32, 256, 1),
        cb(3, ttnn.uint32, 256, 1),
        # 64B-aligned staging for odd-parity rows (16 rows * 2 faces * ct * 64B + 64B align slack).
        cb(4, ttnn.uint32, 64, 16 * 2 * ct + 1),
        cb(5, ttnn.uint32, 64, 16 * 2 * ct + 1),
    ]

    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == num_rt_total, (first, num_rt_total)

    a_src, a_out, a_idx = acc_args
    src_path = str(KERNEL_DIR / "gather.cpp")
    src_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
    base_ct = [ct, out_row_mod, out_tiles_g, out_pad_g, src_row_mod, src_valid, src_pad_g, idx_total]
    reader = ttnn.KernelDescriptor(
        kernel_source=src_path,
        source_type=src_type,
        core_ranges=grid,
        compile_time_args=base_ct + [0] + a_src + a_out + a_idx,
        runtime_args=rt,
        common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=src_path,
        source_type=src_type,
        core_ranges=grid,
        compile_time_args=base_ct + [1] + a_src + a_out + a_idx,
        runtime_args=rt,
        common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, writer], "cbs": cbs}


def _run(src, out, idx_rm, out_row_mod, out_tiles_g, out_pad_g, src_row_mod, src_valid, src_pad_g, idx_total, num_rt_total):
    dev = src.device()
    ct = int(src.padded_shape[-1]) // 32
    acc_args = tuple(list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in (src, out, idx_rm))
    ck = (
        dev.id(),
        ct,
        out_row_mod,
        out_tiles_g,
        out_pad_g,
        src_row_mod,
        src_valid,
        src_pad_g,
        idx_total,
        num_rt_total,
        tuple(tuple(a) for a in acc_args),
    )
    ent = _CACHE.get(ck)
    if ent is None:
        ent = _CACHE[ck] = _build(
            dev, ct, out_row_mod, out_tiles_g, out_pad_g, src_row_mod, src_valid, src_pad_g,
            idx_total, num_rt_total, acc_args,
        )
    addrs = (src.buffer_address(), out.buffer_address(), idx_rm.buffer_address())
    mpd = _MMG.bound_mpd(ent, dev, addrs)
    if mpd is None:
        for kd in ent["kernels"]:
            kd.common_runtime_args = list(addrs)
        pd = ttnn.ProgramDescriptor(kernels=ent["kernels"], semaphores=[], cbs=ent["cbs"])
        mpd = _MMG.remember_bound_mpd(ent, dev, addrs, pd)
    ttnn.generic_op([src, out, idx_rm], mpd)
    return out


def pack_atoms(q, pack_idx_rm, tokens: int, atoms: int):
    """[B, L, C] TILE bf16 -> [B, T, A, C] TILE bf16 (sentinel index == L -> 0.0)."""
    batch, length, channels = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    a_tiles = (atoms + 31) // 32
    a_pad = a_tiles * 32
    l_pad = int(q.padded_shape[1])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([batch, tokens, atoms, channels]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        q.device(),
        ttnn.DRAM_MEMORY_CONFIG,
    )
    return _run(
        q, out, pack_idx_rm,
        out_row_mod=atoms, out_tiles_g=a_tiles, out_pad_g=a_pad,
        src_row_mod=length + 1, src_valid=length, src_pad_g=l_pad,
        idx_total=batch * tokens * atoms, num_rt_total=batch * tokens * a_tiles,
    )


def unpack_atoms(q, unpack_idx_rm, length: int):
    """[B, T, A, C] TILE bf16 -> [B, L, C] TILE bf16."""
    batch, tokens, atoms, channels = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    l_tiles = (length + 31) // 32
    l_pad = l_tiles * 32
    a_pad = int(q.padded_shape[2])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([batch, length, channels]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        q.device(),
        ttnn.DRAM_MEMORY_CONFIG,
    )
    return _run(
        q, out, unpack_idx_rm,
        out_row_mod=length, out_tiles_g=l_tiles, out_pad_g=l_pad,
        src_row_mod=atoms, src_valid=atoms, src_pad_g=a_pad,
        idx_total=batch * length, num_rt_total=batch * l_tiles,
    )
