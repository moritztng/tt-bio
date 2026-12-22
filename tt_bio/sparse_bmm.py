"""120-core exact block-sparse batched matmul `Out[B,M,N] = W[B,M,K] @ X[B,K,N]` for atom<->token maps.

Each `(b, m_tile)` row of `W` only reads its contiguous non-zero K-tile window `[k_start, k_start + k_span)`
precomputed once per fold on host from the sparse `atom_to_token` matrix. Because `W` already contains exact
zeros outside `[k_lo, k_hi)`, summing `[k_start, k_start + k_span)` with `k_span = max(1, max(k_hi - k_lo))`
and `k_start = min(k_lo, Kt - k_span)` is 100% mathematically exact for any sparsity pattern (arbitrary multi-chain,
ligand, or padded layouts) while eliminating ~8-13x wasted dense FLOPs and all surrounding permutes.
"""
from __future__ import annotations
from tt_bio.envflags import env_flag

from pathlib import Path

import torch
import ttnn

from . import genq
from .rne_add import _split_plan

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "sparse_bmm"
TILE = 32
TILE_BYTES = TILE * TILE * 2
K_DEPTH = 4
# The reader pushes K in chunks of K_CHUNK tiles into K_DEPTH-tile CBs. A push never wraps the CB, so every push
# must be K_CHUNK wide: an odd span left a 1-tile push, the next 2-tile reserve straddled the CB end, and compute
# read a stale tile (inf on every a2t row of 9LV4_512, whose span is 9). Spans are rounded up to a multiple.
K_CHUNK = 2

_CACHE: dict = {}
ADDR_WRITE_MODE: str | None = None
STATS = [0, 0]
DUAL_NOC: bool = False  # opt-in dual-NoC reader+writer X split (`reader_dn`/`writer_dn`/`compute_dn`)


def _dev_key(dev):
    try:
        if hasattr(dev, "get_device_ids"):
            return ("mesh", tuple(dev.get_device_ids()))
        if hasattr(dev, "id"):
            return ("dev", int(dev.id()))
    except Exception:
        pass
    return id(dev)


def window_starts(w_pt: torch.Tensor):
    """Host half of `build_window_meta`: return `(starts_buf, k_span)` for dense `[B, M, K]` `w_pt`.

    `starts_buf` is a `[1, L]` int32 torch tensor (`L >= B * Mt`, padded to 8-word alignment) holding
    `k_start[b * Mt + m]`, the first K-tile each row window reads. Returns `(None, 0)` when the shape is not
    tile-aligned or the window is not narrower than K (nothing to save). Every non-zero tile of row
    `b * Mt + m` lies inside `[k_start, k_start + k_span)`, so the windowed sum is exact. `k_span` is a multiple of
    `K_CHUNK`; the extra tiles a rounded window reads are zeros of `W`.
    """
    if w_pt.ndim != 3:
        return None, 0
    B, M, K = (int(d) for d in w_pt.shape)
    if M == 0 or K == 0 or M % TILE or K % TILE:
        return None, 0
    Mt, Kt = M // TILE, K // TILE
    # Check non-zero tiles: reshape [B, Mt, 32, Kt, 32] -> any over (2, 4)
    nz = (w_pt != 0).view(B, Mt, TILE, Kt, TILE).any(dim=4).any(dim=2)  # [B, Mt, Kt]
    nz_flat = nz.view(B * Mt, Kt)
    has_nz = nz_flat.any(dim=1)
    k_idx = torch.arange(Kt, dtype=torch.int64).unsqueeze(0)
    k_lo = torch.where(nz_flat, k_idx, torch.full_like(k_idx, Kt)).min(dim=1).values
    k_hi = torch.where(nz_flat, k_idx + 1, torch.zeros_like(k_idx)).max(dim=1).values
    spans = torch.where(has_nz, k_hi - k_lo, torch.zeros_like(k_lo))
    k_span = int(spans.max().item()) if spans.numel() else 0
    k_span = max(K_CHUNK, -(-k_span // K_CHUNK) * K_CHUNK)
    if k_span >= Kt:
        return None, 0
    k_start = torch.where(has_nz, torch.clamp(k_lo, max=Kt - k_span), torch.zeros_like(k_lo))
    L = ((B * Mt + 7) // 8) * 8
    buf = torch.zeros((1, L), dtype=torch.int32)
    buf[0, :B * Mt] = k_start.to(torch.int32)
    return buf, k_span


def pack_windows(w_pt: torch.Tensor, starts_buf: torch.Tensor, k_span: int) -> torch.Tensor:
    """Slice each `(b, m)` row of dense `[B, M, K]` `w_pt` to its contiguous `[k0 : k0 + k_span]` tile window,
    returning compact `[B, M, k_span * TILE]`. 100% mathematically exact (all entries outside the window are 0)."""
    B, M, K = (int(d) for d in w_pt.shape)
    Mt, Kt = M // TILE, K // TILE
    ks = starts_buf[0, :B * Mt].long().view(B, Mt)  # [B, Mt]
    offs = torch.arange(k_span, dtype=torch.int64).view(1, 1, k_span)
    idx = (ks.unsqueeze(-1) + offs).clamp(0, Kt - 1)  # [B, Mt, k_span]
    # [B, Mt, 32, Kt, 32] -> [B, Mt, Kt, 32, 32]
    wt = w_pt.view(B, Mt, TILE, Kt, TILE).permute(0, 1, 3, 2, 4).contiguous()
    idx_e = idx.unsqueeze(-1).unsqueeze(-1).expand(B, Mt, k_span, TILE, TILE)
    wc = torch.gather(wt, 2, idx_e)  # [B, Mt, k_span, 32, 32]
    return wc.permute(0, 1, 3, 2, 4).contiguous().view(B, M, k_span * TILE)


def window_starts_from_tok_idx(tok_idx: torch.Tensor, ref_mask: torch.Tensor, num_tokens: int, num_atoms: int | None = None):
    """O(B * Na) equivalent of `window_starts(scatter_m)` computed directly from token indices and mask."""
    if tok_idx.ndim != 2 or ref_mask.ndim != 2 or tok_idx.shape != ref_mask.shape:
        raise ValueError(f"expected matching [B, Na] tensors, got {tuple(tok_idx.shape)} and {tuple(ref_mask.shape)}")
    B, Na = (int(d) for d in tok_idx.shape)
    L = int(num_tokens)
    if num_atoms is not None and int(num_atoms) != Na:
        raise ValueError(f"num_atoms={num_atoms} does not match tok_idx.shape[1]={Na}")
    if L == 0 or Na == 0 or L % TILE or Na % TILE:
        return None, 0
    Mt, Kt = L // TILE, Na // TILE
    ti = tok_idx.to(torch.int64)
    valid = (ref_mask != 0) & (ti >= 0) & (ti < L)
    k_lo = torch.full((B * Mt,), Kt, dtype=torch.int64, device=ti.device)
    k_hi = torch.zeros((B * Mt,), dtype=torch.int64, device=ti.device)
    has_nz = torch.zeros((B * Mt,), dtype=torch.bool, device=ti.device)
    if bool(valid.any().item()):
        b_idx = torch.arange(B, dtype=torch.int64, device=ti.device).unsqueeze(1).expand(B, Na)
        kt_idx = (torch.arange(Na, dtype=torch.int64, device=ti.device) // TILE).unsqueeze(0).expand(B, Na)
        rows = (b_idx * Mt + (ti // TILE))[valid]
        kts = kt_idx[valid]
        k_lo.scatter_reduce_(0, rows, kts, reduce="amin", include_self=True)
        k_hi.scatter_reduce_(0, rows, kts + 1, reduce="amax", include_self=True)
        has_nz[rows] = True
    spans = torch.where(has_nz, k_hi - k_lo, torch.zeros_like(k_lo))
    k_span = int(spans.max().item()) if spans.numel() else 0
    k_span = max(K_CHUNK, -(-k_span // K_CHUNK) * K_CHUNK)
    if k_span >= Kt:
        return None, 0
    k_start = torch.where(has_nz, torch.clamp(k_lo, max=Kt - k_span), torch.zeros_like(k_lo))
    pad_len = ((B * Mt + 7) // 8) * 8
    buf = torch.zeros((1, pad_len), dtype=torch.int32, device=ti.device)
    buf[0, :B * Mt] = k_start.to(torch.int32)
    return buf, k_span


def build_window_meta(w_pt: torch.Tensor, dev):
    """`window_starts` plus the device upload: `(starts_tt, k_span)`, `starts_tt` a `[1, L]` uint32 ROW_MAJOR
    DRAM tensor. `(None, 0)` when `window_starts` finds nothing to save."""
    buf, k_span = window_starts(w_pt)
    if buf is None:
        return None, 0
    starts_tt = ttnn.from_torch(
        buf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return starts_tt, k_span


def _assign_units(device, num_units: int):
    num_cores, core_grid, cg1, cg2, work1, work2 = _split_plan(device, num_units)
    assign, placed = {}, 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    assign[(cx, cy)] = (placed, per_core)
                    placed += per_core
    assert (len(assign), placed) == (num_cores, num_units), (len(assign), placed, num_units)
    plan_ct = genq.compact_plan(assign, core_grid) if genq.compact() else None
    genq_ct = [1] + plan_ct if plan_ct else [0] * 8
    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if plan_ct is None:
        for (cx, cy), (fst, per_core) in assign.items():
            rd_rt[cx][cy] = [fst, per_core]
            cp_rt[cx][cy] = [per_core]
            wr_rt[cx][cy] = [fst, per_core]
    return core_grid, genq_ct, rd_rt, cp_rt, wr_rt


def _cb_tile(idx: int, core_grid, n_tiles: int):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
    return ttnn.CBDescriptor(total_size=n_tiles * TILE_BYTES, core_ranges=core_grid, format_descriptors=[fmt])


def _cb_raw(idx: int, core_grid, page_bytes: int):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=page_bytes)
    return ttnn.CBDescriptor(total_size=page_bytes, core_ranges=core_grid, format_descriptors=[fmt])


def _build_dn(dev, B: int, W_B: int, Mt: int, Kt: int, Nt: int, nb: int, kc: int, compact_w: int, w, x, starts, out, ckc):
    num_units = B * Mt * (Nt // nb)
    core_grid, genq_ct, rd_rt, cp_rt, wr_rt = _assign_units(dev, num_units)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    nb_lo = nb // 2
    nb_hi = nb - nb_lo

    rd_ct = [Mt, Kt, Nt, nb, W_B, kc] + acc(w) + acc(x) + acc(starts) + genq_ct + [compact_w]
    wr_ct = [Mt, Kt, Nt, nb, W_B, kc] + acc(x) + acc(starts) + acc(out) + genq_ct
    cp_ct = [nb] + genq_ct

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_dn.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=rd_ct, runtime_args=rd_rt, common_runtime_args=[0, 0, 0, 1],
        config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_dn.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=wr_ct, runtime_args=wr_rt, common_runtime_args=[0, 0, 0, 1],
        config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_dn.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=cp_ct, runtime_args=cp_rt, common_runtime_args=[1],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ckc, "math_fidelity", ttnn.MathFidelity.HiFi4),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ))

    st_bytes = int(starts.shape[-1]) * 4
    depth = max(4, 2 * kc)
    cbs = [
        _cb_tile(0, core_grid, depth),
        _cb_tile(1, core_grid, depth * nb_lo),
        _cb_tile(2, core_grid, depth * nb_hi),
        _cb_raw(3, core_grid, st_bytes),
        _cb_raw(4, core_grid, st_bytes),
        _cb_tile(16, core_grid, 2 * nb),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe, 0, 0, 1]
        ADDR_WRITE_MODE = ("in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe
                           else "rebuild_pd")
        pd.kernels[0].common_runtime_args = [0, 0, 0, 1]
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "dn": True}


def _build(dev, B: int, W_B: int, Mt: int, Kt: int, Nt: int, nb: int, compact_w: int, w, x, starts, out, ckc):
    num_units = B * Mt * (Nt // nb)
    core_grid, genq_ct, rd_rt, cp_rt, wr_rt = _assign_units(dev, num_units)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    rd_ct = [Mt, Kt, Nt, nb, W_B] + acc(w) + acc(x) + acc(starts) + genq_ct + [compact_w]
    wr_ct = [Nt, nb] + acc(out) + genq_ct
    cp_ct = [nb] + genq_ct

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=rd_ct, runtime_args=rd_rt, common_runtime_args=[0, 0, 0, 1],
        config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=wr_ct, runtime_args=wr_rt, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=cp_ct, runtime_args=cp_rt, common_runtime_args=[1],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ckc, "math_fidelity", ttnn.MathFidelity.HiFi4),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ))

    st_bytes = int(starts.shape[-1]) * 4
    cbs = [
        _cb_tile(0, core_grid, K_DEPTH),
        _cb_tile(1, core_grid, K_DEPTH * nb),
        _cb_raw(2, core_grid, st_bytes),
        _cb_tile(16, core_grid, 2 * nb),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)

    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe, 0, 0, 1]
        ADDR_WRITE_MODE = ("in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe
                           else "rebuild_pd")
        pd.kernels[0].common_runtime_args = [0, 0, 0, 1]
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def sparse_bmm(w: ttnn.Tensor, x: ttnn.Tensor, starts: ttnn.Tensor, k_span: int,
               compute_kernel_config=None, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """Compute `Out[B, M, N] = W[W_B, M, K] @ X[B, K, N]` (`W_B in {1, B}`) over `[k_start, k_start + k_span)`."""
    if (w.dtype != ttnn.bfloat16 or x.dtype != ttnn.bfloat16
            or w.layout != ttnn.TILE_LAYOUT or x.layout != ttnn.TILE_LAYOUT
            or w.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or len(w.shape) != 3 or len(x.shape) != 3
            or int(w.shape[0]) not in (1, int(x.shape[0]))):
        STATS[1] += 1
        return None
    W_B, M, Kw = (int(d) for d in w.shape)
    B, K, N = (int(d) for d in x.shape)
    if (M % TILE or K % TILE or Kw % TILE or N % TILE
            or k_span <= 0 or k_span % K_CHUNK or k_span > K // TILE):
        STATS[1] += 1
        return None
    compact_w = 1 if (Kw == k_span * TILE and Kw != K) else 0
    if not compact_w and Kw != K:
        STATS[1] += 1
        return None
    Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
    if int(starts.shape[-1]) < W_B * Mt:
        STATS[1] += 1
        return None
    nb = 4 if Nt % 4 == 0 else (2 if Nt % 2 == 0 else 1)
    dev = w.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config)
    import os as _os
    use_dn = (nb >= 2) and (DUAL_NOC or env_flag("TT_BIO_SPARSE_BMM_DN", False))
    kc = (4 if (k_span % 4 == 0 and env_flag("TT_BIO_SPARSE_BMM_KC4", True)) else 2) if use_dn else 0
    fid = getattr(compute_kernel_config, "math_fidelity", ttnn.MathFidelity.HiFi4)
    key = (_dev_key(dev), B, W_B, Mt, Kt, Nt, nb, compact_w, int(starts.shape[-1]), fid, genq.compact(),
           w.memory_config().buffer_type, x.memory_config().buffer_type,
           starts.memory_config().buffer_type, memory_config.buffer_type, use_dn, kc)
    entry = _CACHE.get(key)
    if entry is None:
        if use_dn:
            entry = _CACHE[key] = _build_dn(dev, B, W_B, Mt, Kt, Nt, nb, kc, compact_w, w, x, starts, out, compute_kernel_config)
        else:
            entry = _CACHE[key] = _build(dev, B, W_B, Mt, Kt, Nt, nb, compact_w, w, x, starts, out, compute_kernel_config)
    cr_rd = [w.buffer_address(), x.buffer_address(), starts.buffer_address(), int(k_span)]
    cr_wr = ([x.buffer_address(), starts.buffer_address(), out.buffer_address(), int(k_span)]
             if use_dn else [out.buffer_address()])
    cr_cp = [int(k_span)]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = cr_rd
        pd.kernels[1].common_runtime_args = cr_wr
        pd.kernels[2].common_runtime_args = cr_cp
    else:
        reader, writer, compute = entry["kernels"]
        reader.common_runtime_args = cr_rd
        writer.common_runtime_args = cr_wr
        compute.common_runtime_args = cr_cp
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([w, x, starts, out], pd)
    STATS[0] += 1
    return out
