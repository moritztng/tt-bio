"""PairWeightedAveraging's tail for 32-wide heads in one kernel: gate, head sum and output projection.

After the head contraction `o` [heads, rows*32, T] (head-major, as the batched matmul leaves it), the channel-major
path (`tenstorrent._PWA_CMAJOR`) runs an outer permute of o, the gate projection W_g^T @ m^T, the sigmoid multiply and
the output projection W_o^T @ (o * g) as four ops, each a pass over a [rows, heads*32, T] tensor. Here a core takes one
(MSA row, token tile) at a time: it reads m^T's tiles and o's tiles straight from the head-major layout, forms the
gate in dest, multiplies, and sums the heads against W_o^T held in L1, so o and m^T are read once, [rows, c_m, T] is
written once and nothing heads*32 wide is written at all. The weights are the plain [heads*32, c_m] and
[c_m, heads*32] tensors, not repeated over rows.

`tail` returns [rows, c_m, T] or None, and None means the caller keeps its own path.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from . import core_split
from . import mm_generic as MG

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pwa_tail"
M_CB, O_CB, WG_CB, WO_CB, X_CB, OUT_CB = 0, 1, 2, 3, 4, 16
DEPTH = 2              # units of m and o in flight per core
_CACHE: dict = {}
STATS = [0, 0]         # calls served, calls declined


def _build(mt, o, wg, wo, out, rows, tt, km, ht, fidelity, max_cores, sig):
    g = mt.device().compute_with_storage_grid_size()
    _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, rows * tt, max_cores)
    tile = MG.tile_bytes(ttnn.bfloat16)

    def cb(idx, tiles):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=tile)
        return ttnn.CBDescriptor(total_size=tiles * tile, core_ranges=grid, format_descriptors=[fmt])

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per]
                    first += per
    assert first == rows * tt, (first, rows, tt)
    rct = [rows, tt, km, ht]
    for t in (mt, o, wg, wo):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [tt, km] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=rct, runtime_args=rd, common_runtime_args=[0] * 4,
                                   config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=wct, runtime_args=wr, common_runtime_args=[0],
                                   config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[km, ht, 4 if ht % 4 == 0 else 2 if ht % 2 == 0 else 1, sig], runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True))
    cbs = [cb(M_CB, DEPTH * km), cb(O_CB, DEPTH * ht), cb(WG_CB, ht * km), cb(WO_CB, ht * km), cb(X_CB, ht),
           cb(OUT_CB, DEPTH * km)]
    return [reader, writer, compute], cbs


def tail(mt, o, wg, wo, compute_kernel_config=None, max_cores=0, sig=0):
    """``wo @ (o' * sigmoid(wg @ mt))`` as a new [rows, c_m, T] bf16 DRAM tensor, o' being `o` read row-major.

    `mt` [rows, c_m, T] is the normed MSA block channel-major, `o` [heads, rows*32, T] the head contraction,
    `wg` [heads*32, c_m] and `wo` [c_m, heads*32] the transposed gate and output weights. `sig` picks the sigmoid:
    0 metal's bf16 one (what the stock gate multiply runs), 1 / 2 the degree-8 / degree-6 polynomial of
    kernels/trimul_gin_moved/sigmoid_poly.hpp (3.0e-4 / 7.4e-4), 3 metal's fp32 one, 4 none (time attribution only).
    """
    out = _tail(mt, o, wg, wo, compute_kernel_config, max_cores, sig)
    STATS[out is None] += 1
    return out


def _tail(mt, o, wg, wo, compute_kernel_config, max_cores, sig):
    if compute_kernel_config is not None and not compute_kernel_config.fp32_dest_acc_en:
        return None
    fidelity = ttnn.MathFidelity.HiFi4 if compute_kernel_config is None else compute_kernel_config.math_fidelity
    for t in (mt, o, wg, wo):
        if (t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or [int(d) for d in t.padded_shape] != [int(d) for d in t.shape]):
            return None
    sm, so, sg, sw = ([int(d) for d in t.shape] for t in (mt, o, wg, wo))
    if len(sm) != 3 or len(so) != 3 or len(sg) != 2 or len(sw) != 2:
        return None
    rows, cm, T = sm
    heads = so[0]
    if so != [heads, rows * 32, T] or sg != [heads * 32, cm] or sw != [cm, heads * 32] or cm % 32 or T % 32:
        return None
    km, ht, tt = cm // 32, heads, T // 32
    dev = mt.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cm, T]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    key = (dev.id(), rows, cm, T, heads, fidelity, max_cores, sig,
           tuple(t.memory_config().buffer_type for t in (mt, o, wg, wo)))
    if key not in _CACHE:
        _CACHE[key] = _build(mt, o, wg, wo, out, rows, tt, km, ht, fidelity, max_cores, sig)
    kernels, cbs = _CACHE[key]
    kernels[0].common_runtime_args = [t.buffer_address() for t in (mt, o, wg, wo)]
    kernels[1].common_runtime_args = [out.buffer_address()]
    return ttnn.generic_op([mt, o, wg, wo, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
