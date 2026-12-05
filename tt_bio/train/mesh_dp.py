"""Single-process SPMD MeshDevice data-parallel helpers for device-resident training (D89).

On a Blackhole Galaxy (8x4), Ethernet fabric CCL (``tt_bio.train.ccl``) runs inside a single
process holding a ``MeshDevice`` (or submesh). All chips execute identical SPMD programs:
weights, optimizer masters, and constants are replicated identically across the mesh (plain
``ttnn.from_torch(..., device=mesh)``), while per-rank batch inputs and tiny per-rank outputs
cross the host via ``ShardTensorToMesh(mesh, dim=0)`` and ``ConcatMeshToTensor(mesh, dim=0)``.

Zero ``ttnn`` import at module load (preserves ``tests/test_training_opt_in.py``).
"""
from __future__ import annotations

import contextlib
import hashlib
from typing import Any, List, Mapping, Sequence, Tuple

__all__ = [
    "mesh_world",
    "mesh_shape",
    "is_multi_chip",
    "use_mesh_device",
    "open_galaxy_submesh",
    "put_sharded",
    "put_sharded_2d",
    "put_replicated",
    "read_sharded",
    "read_sharded_rm",
    "read_rep0",
    "read_axis0_sum",
    "read_axis0_vectors",
    "read_axis0_shards",
    "assert_mesh_consensus",
    "stack_batches",
    "unstack_leading",
    "MeshBridge",
    "select_per_rank_candidate",
]


def mesh_world(device) -> int:
    """Return number of physical chips in ``device`` (1 for single-chip or None)."""
    if device is None:
        return 1
    fn = getattr(device, "get_num_devices", None)
    return int(fn()) if callable(fn) else 1


def mesh_shape(device) -> Tuple[int, int]:
    """Return ``(rm, cm)`` 2D mesh shape for ``device`` (``(1, 1)`` for single chip)."""
    if device is None:
        return (1, 1)
    shp = getattr(device, "shape", None)
    if shp is not None:
        vals = tuple(int(d) for d in shp)
        if len(vals) == 2:
            return vals
        if len(vals) == 1:
            return (1, vals[0])
    w = mesh_world(device)
    return (1, w)


def is_multi_chip(device) -> bool:
    """True when ``device`` is a multi-chip MeshDevice."""
    return mesh_world(device) > 1


@contextlib.contextmanager
def use_mesh_device(mesh):
    """Temporarily bind ``tt_bio.tenstorrent._device`` to ``mesh`` without closing it on exit.

    Every internal ``tenstorrent.get_device()`` call inside ``Trunk``, ``DeviceFolds``,
    ``DeviceHeads``, and custom ``generic_op`` wrappers receives ``mesh`` automatically.
    Also configures ``tenstorrent.CORE_GRID_MAIN`` / ``COMPUTE_GRID_MAIN`` and ``_dest_guard``
    from ``mesh`` so Blackhole Galaxy runs on its real 12x10 (120c) or 11x10 grid instead of
    the import-time fallback.
    """
    from .. import tenstorrent as T

    prev = T._device
    T._device = mesh
    if hasattr(mesh, "compute_with_storage_grid_size"):
        T._configure_active_compute_grid(mesh)
        try:
            T._dest_guard.install(mesh)
        except Exception:
            pass
    try:
        yield mesh
    finally:
        T._device = prev


@contextlib.contextmanager
def open_galaxy_submesh(
    target_shape: Tuple[int, int],
    *,
    full_shape: Tuple[int, int] = (8, 4),
    max_payload_bytes: int = 8192,
    trace: str | None = None,
    eth_dispatch: bool | None = None,
):
    """Open a clean single-submesh Blackhole Galaxy ``MeshDevice`` and bind ``tenstorrent._device``.

    Enforces ``tt-metal`` ``mesh_device.cpp:861``: always opens ``full_shape`` with
    ``FABRIC_1D_RING`` (``max_packet_payload_size_bytes >= 8192``), creates at most ONE submesh
    without ever running ops on ``full``, and closes ``sub`` then ``full`` on exit.
    When ``eth_dispatch`` is True (or ``None`` on a Blackhole host supporting ETH dispatch),
    opens with ``DispatchCoreType.ETH`` so all chips use the full 12x10 (120-core) compute grid
    while active Ethernet links serve the 2D Ring fabric.
    """
    import ttnn
    from .ccl import configure_fp32_ring_fabric

    rm, cm = int(target_shape[0]), int(target_shape[1])
    fr, fc = int(full_shape[0]), int(full_shape[1])
    if rm <= 0 or cm <= 0 or rm > fr or cm > fc:
        raise ValueError(f"invalid target_shape {target_shape} for full_shape {full_shape}")

    configure_fp32_ring_fabric(max_payload_bytes)
    open_kw: dict[str, Any] = {}
    if trace:
        from ..tenstorrent import trace_region_bytes
        open_kw["trace_region_size"] = trace_region_bytes(trace)
    use_eth = eth_dispatch
    if use_eth is None:
        from .. import tenstorrent as T
        use_eth = (not T.is_wormhole()) and T.bh_eth_dispatch()
    if use_eth:
        open_kw["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    full = ttnn.open_mesh_device(ttnn.MeshShape(fr, fc), **open_kw)
    sub = None
    try:
        active = full if (rm == fr and cm == fc) else full.create_submesh(ttnn.MeshShape(rm, cm))
        if active is not full:
            sub = active
        with use_mesh_device(active):
            yield active
    finally:
        if sub is not None:
            try:
                ttnn.synchronize_device(sub)
            except Exception:
                pass
            ttnn.close_mesh_device(sub)
        else:
            try:
                ttnn.synchronize_device(full)
            except Exception:
                pass
        ttnn.close_mesh_device(full)


def put_sharded(tensor, device, *, dtype=None, layout=None, memory_config=None):
    """Upload a host torch tensor sharded along ``dim=0`` across a multi-chip MeshDevice.

    On a single-chip device (``world == 1``), falls back to plain ``ttnn.from_torch``.
    ``tensor.shape[0]`` must be divisible by ``mesh_world(device)``.
    For large tile-aligned multi-chip uploads, uploads ROW_MAJOR and tilizes on card in parallel
    across all ``world`` chips to avoid serial host software tilization (bit-identical).
    """
    import ttnn

    w = mesh_world(device)
    if w > 1 and int(tensor.shape[0]) % w != 0:
        raise ValueError(f"put_sharded: dim 0 ({tensor.shape[0]}) not divisible by mesh world {w}")
    want_layout = ttnn.TILE_LAYOUT if layout is None else layout
    kw: dict[str, Any] = {
        "device": device,
        "layout": want_layout,
    }
    if dtype is not None:
        kw["dtype"] = dtype
    if memory_config is not None:
        kw["memory_config"] = memory_config
    if w > 1:
        kw["mesh_mapper"] = ttnn.ShardTensorToMesh(device, dim=0)
    # Tilize on card in parallel across all `w` chips instead of serial host CPU tilizing:
    # - float32 (4 B/elem) satisfies ROW_MAJOR alignment at any width >= 1
    # - bfloat16 with width % 32 == 0 is 64-B aligned regardless of height (e.g. [B, 1, 256], [B, 1, 1, 384])
    eff_f32 = (dtype == ttnn.float32) or (dtype is None and str(getattr(tensor, "dtype", "")) == "torch.float32")
    eff_bf16 = (dtype == ttnn.bfloat16) or (dtype is None and str(getattr(tensor, "dtype", "")) == "torch.bfloat16")
    card_tilize = (
        w > 1
        and want_layout == ttnn.TILE_LAYOUT
        and hasattr(ttnn, "to_layout")
        and tensor.ndim >= 2
        and (
            eff_f32
            or (eff_bf16 and int(tensor.shape[-1]) % 32 == 0)
        )
    )
    if card_tilize:
        kw["layout"] = ttnn.ROW_MAJOR_LAYOUT
        rm = ttnn.from_torch(tensor.contiguous(), **kw)
        out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
        if out is not rm:
            ttnn.deallocate(rm)
        return out
    return ttnn.from_torch(tensor.contiguous(), **kw)


def put_sharded_2d(
    tensor,
    device,
    shape_2d: Tuple[int, int] | None = None,
    dims: Tuple[int | None, int | None] = (0, None),
    *,
    dtype=None,
    layout=None,
    memory_config=None,
):
    """Upload a host torch tensor with 2D mesh placement (e.g. ``dims=(0, None)`` for axis-0 sharding)."""
    import torch
    import ttnn

    w = mesh_world(device)
    target_layout = ttnn.TILE_LAYOUT if layout is None else layout
    kw: dict[str, Any] = {
        "device": device,
        "layout": target_layout,
    }
    if dtype is not None:
        kw["dtype"] = dtype
    if memory_config is not None:
        kw["memory_config"] = memory_config
    if w > 1:
        shp = mesh_shape(device) if shape_2d is None else tuple(int(v) for v in shape_2d)
        kw["mesh_mapper"] = ttnn.ShardTensor2dMesh(device, shp, dims=dims)
    # Match put_sharded: upload ROW_MAJOR and tilize on-device (20x faster H2D on Galaxy).
    eff_f32 = (dtype == ttnn.float32) or (dtype is None and tensor.dtype == torch.float32)
    eff_bf16 = (dtype == ttnn.bfloat16) or (dtype is None and tensor.dtype == torch.bfloat16)
    card_tilize = (
        w > 1
        and target_layout == ttnn.TILE_LAYOUT
        and hasattr(ttnn, "to_layout")
        and tensor.ndim >= 2
        and (eff_f32 or (eff_bf16 and int(tensor.shape[-1]) % 32 == 0))
    )
    if card_tilize:
        kw["layout"] = ttnn.ROW_MAJOR_LAYOUT
        rm = ttnn.from_torch(tensor.contiguous(), **kw)
        out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
        if out is not rm:
            ttnn.deallocate(rm)
        return out
    return ttnn.from_torch(tensor.contiguous(), **kw)


def put_replicated(tensor, device, *, dtype=None, layout=None, memory_config=None):
    """Upload a host torch tensor replicated identically across every chip of ``device``."""
    import torch
    import ttnn

    w = mesh_world(device)
    target_layout = ttnn.TILE_LAYOUT if layout is None else layout
    kw: dict[str, Any] = {
        "device": device,
        "layout": target_layout,
    }
    if dtype is not None:
        kw["dtype"] = dtype
    if memory_config is not None:
        kw["memory_config"] = memory_config
    eff_f32 = (dtype == ttnn.float32) or (dtype is None and tensor.dtype == torch.float32)
    eff_bf16 = (dtype == ttnn.bfloat16) or (dtype is None and tensor.dtype == torch.bfloat16)
    card_tilize = (
        w > 1
        and target_layout == ttnn.TILE_LAYOUT
        and hasattr(ttnn, "to_layout")
        and tensor.ndim >= 2
        and (eff_f32 or (eff_bf16 and int(tensor.shape[-1]) % 32 == 0))
    )
    if card_tilize:
        kw["layout"] = ttnn.ROW_MAJOR_LAYOUT
        rm = ttnn.from_torch(tensor.contiguous(), **kw)
        out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
        if out is not rm:
            ttnn.deallocate(rm)
        return out
    return ttnn.from_torch(tensor.contiguous(), **kw)


def _can_card_untilize(tt_tensor) -> bool:
    """True when ``tt_tensor`` can safely run ``ttnn.to_layout(..., ROW_MAJOR_LAYOUT)`` on card."""
    import ttnn

    if not hasattr(ttnn, "to_layout") or getattr(tt_tensor, "layout", None) != ttnn.TILE_LAYOUT:
        return False
    sh = getattr(tt_tensor, "shape", None)
    if sh is None or len(sh) < 2:
        return False
    n_elems = 1
    for d in sh:
        n_elems *= int(d)
    if n_elems < 1024:
        return False
    dt = getattr(tt_tensor, "dtype", None)
    last_dim = int(sh[-1])
    if dt == ttnn.float32:
        return last_dim >= 1
    if dt == ttnn.bfloat16:
        return (last_dim % 2) == 0
    return False


def _extract_host_shards(host_t, w: int):
    """Extract and concatenate ``w`` per-chip host shards along dim 0 in parallel."""
    import torch
    import ttnn

    shards = ttnn.get_device_tensors(host_t)
    s0 = ttnn.to_torch(shards[0])
    d0 = int(s0.shape[0])
    want_shape = (w * d0,) + tuple(int(d) for d in s0.shape[1:])
    out = torch.empty(want_shape, dtype=s0.dtype)
    out[:d0].copy_(s0)

    def _copy_shard(i: int) -> None:
        out[i * d0:(i + 1) * d0].copy_(ttnn.to_torch(shards[i]))

    list(_get_d2h_pool().map(_copy_shard, range(1, w)))
    return out


def read_sharded(tt_tensor, device=None):
    """Read a per-rank sharded device tensor to host torch concatenated along ``dim=0``.

    For multi-chip ``TILE_LAYOUT`` tensors with >= 1024 elements per chip, untilizes on-device
    across all chips in parallel and bulk-DMAs via ``.cpu()`` instead of serial host CPU
    software untilization.
    """
    import ttnn

    dev = tt_tensor.device() if device is None else device
    w = mesh_world(dev)
    if w > 1:
        if _can_card_untilize(tt_tensor) and hasattr(tt_tensor, "cpu") and hasattr(ttnn, "get_device_tensors"):
            tmp_rm = ttnn.to_layout(tt_tensor, ttnn.ROW_MAJOR_LAYOUT)
            try:
                host_t = tmp_rm.cpu()
            finally:
                if tmp_rm is not tt_tensor:
                    ttnn.deallocate(tmp_rm)
            return _extract_host_shards(host_t, w)
        return ttnn.to_torch(tt_tensor, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))
    return ttnn.to_torch(tt_tensor)


def read_sharded_rm(tt_tensor, device=None, *, as_bf16: bool = False, out_buf=None):
    """Untilize on-device (optionally casting to bfloat16) and bulk-DMA a sharded MeshDevice tensor.

    Transfers exactly 1x bytes across all chips (zero axis-1 redundancy) and copies shards in
    parallel into a reusable preallocated CPU torch tensor (zero page faults on steady-state steps)
    whose buffer can be reduced in-place over TCP and re-uploaded via :func:`put_sharded` with
    zero extra host copies.
    """
    import torch
    import ttnn

    dev = tt_tensor.device() if device is None else device
    tmp_cast = None
    tmp_rm = None
    src = tt_tensor
    try:
        if as_bf16 and getattr(tt_tensor, "dtype", None) != ttnn.bfloat16:
            tmp_cast = ttnn.typecast(tt_tensor, ttnn.bfloat16)
            src = tmp_cast
        if (
            hasattr(ttnn, "to_layout")
            and getattr(src, "layout", None) == ttnn.TILE_LAYOUT
            and len(src.shape) >= 2
        ):
            tmp_rm = ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT)
            if tmp_cast is not None and tmp_cast is not tt_tensor:
                ttnn.deallocate(tmp_cast)
                tmp_cast = None
            src = tmp_rm
        host_t = src.cpu() if hasattr(src, "cpu") else src
    finally:
        if tmp_rm is not None and tmp_rm is not tt_tensor:
            ttnn.deallocate(tmp_rm)
        if tmp_cast is not None and tmp_cast is not tt_tensor:
            ttnn.deallocate(tmp_cast)
    want_dtype = torch.bfloat16 if as_bf16 else torch.float32
    w = mesh_world(dev)
    if w > 1:
        def _shard_to_torch(s):
            if (
                hasattr(s, "to_torch_with_padded_shape")
                and getattr(s, "shape", None) == getattr(s, "padded_shape", None)
            ):
                t = s.to_torch_with_padded_shape()
            else:
                t = ttnn.to_torch(s)
            return t if t.dtype == want_dtype else t.to(want_dtype)

        shards = ttnn.get_device_tensors(host_t)
        s0 = _shard_to_torch(shards[0])
        d0 = int(s0.shape[0])
        want_shape = (w * d0,) + tuple(int(d) for d in s0.shape[1:])
        if (
            out_buf is not None
            and isinstance(out_buf, torch.Tensor)
            and tuple(out_buf.shape) == want_shape
            and out_buf.dtype == want_dtype
            and out_buf.is_contiguous()
        ):
            out = out_buf
        else:
            out = torch.empty(want_shape, dtype=want_dtype)
        out[:d0].copy_(s0)

        def _copy_shard(i: int) -> None:
            out[i * d0:(i + 1) * d0].copy_(_shard_to_torch(shards[i]))

        list(_get_d2h_pool().map(_copy_shard, range(1, w)))
        return out
    t = ttnn.to_torch(host_t)
    if t.dtype != want_dtype:
        t = t.to(want_dtype)
    return t.contiguous()


def read_rep0(tt_tensor, device=None):
    """Read chip 0's copy of a replicated MeshDevice tensor (4 B for scalars, zero peer PCIe)."""
    import ttnn

    dev = tt_tensor.device() if device is None else device
    if mesh_world(dev) > 1:
        shards = ttnn.get_device_tensors(tt_tensor)
        return ttnn.to_torch(shards[0])
    return ttnn.to_torch(tt_tensor)


def read_axis0_sum(tt_tensor, shape_2d: Tuple[int, int] | None = None, device=None) -> float:
    """Sum scalar[0] across the ``rm`` row representatives ``r * cm`` in exact float64.

    Used for Axis-0 SPMD ZeRO-1 global clip norm: each row ``r`` owns a disjoint shard replicated
    across its ``cm`` columns, so reading only chips ``0, cm, 2*cm, ...`` computes the exact
    global sum of squares in ``4 * rm`` bytes (32 bytes on an 8x4 Galaxy).
    """
    import ttnn

    dev = tt_tensor.device() if device is None else device
    if mesh_world(dev) <= 1:
        return float(ttnn.to_torch(tt_tensor).float().reshape(-1)[0].item())
    rm, cm = mesh_shape(dev) if shape_2d is None else (int(shape_2d[0]), int(shape_2d[1]))
    shards = ttnn.get_device_tensors(tt_tensor)
    total = 0.0
    for r in range(rm):
        total += float(ttnn.to_torch(shards[r * cm]).float().reshape(-1)[0].item())
    return total


def read_axis0_vectors(tt_tensor, shape_2d: Tuple[int, int] | None = None, device=None) -> list:
    """Read flat float32 numpy vectors from the ``rm`` row representatives ``r * cm``.

    Used by Axis-0 SPMD ZeRO-1 to collect exact per-parameter squared gradient norms (and
    ``dead_grads`` flags) for all sharded Muon parameters in one tiny readback (~1.3 KB on 8x4)
    without running a device binary-tree scalar reduction.
    """
    import ttnn

    dev = tt_tensor.device() if device is None else device
    if mesh_world(dev) <= 1:
        return [ttnn.to_torch(tt_tensor).float().numpy().reshape(-1)]
    rm, cm = mesh_shape(dev) if shape_2d is None else (int(shape_2d[0]), int(shape_2d[1]))
    shards = ttnn.get_device_tensors(tt_tensor)
    return [ttnn.to_torch(shards[r * cm]).float().numpy().reshape(-1) for r in range(rm)]


_D2H_POOL = None


def _get_d2h_pool():
    global _D2H_POOL
    if _D2H_POOL is None:
        import concurrent.futures
        _D2H_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="d2h")
    return _D2H_POOL


def read_axis0_shards(
    tt_tensor,
    shape_2d: Tuple[int, int] | None = None,
    device=None,
    *,
    out_buf=None,
):
    """Read axis-0 sharded (axis-1 replicated) ``[k_shard, ...]`` tensors from rows ``0..rm-1``
    and concatenate along axis 0 into one contiguous float32 numpy array ``[rm * k_shard, ...]``."""
    import numpy as np
    import ttnn

    dev = tt_tensor.device() if device is None else device
    if mesh_world(dev) <= 1:
        return np.ascontiguousarray(ttnn.to_torch(tt_tensor).float().numpy(), dtype=np.float32)
    rm, cm = mesh_shape(dev) if shape_2d is None else (int(shape_2d[0]), int(shape_2d[1]))
    # Untilize on-device to ROW_MAJOR and bulk-DMA to host via .cpu(), avoiding slow CPU untilize.
    tmp_rm = None
    src = tt_tensor
    if (
        hasattr(ttnn, "to_layout")
        and getattr(tt_tensor, "layout", None) == ttnn.TILE_LAYOUT
        and len(tt_tensor.shape) >= 2
    ):
        tmp_rm = ttnn.to_layout(tt_tensor, ttnn.ROW_MAJOR_LAYOUT)
        src = tmp_rm
    try:
        host_t = src.cpu() if hasattr(src, "cpu") else src
        shards = ttnn.get_device_tensors(host_t)
        row_shards = [shards[r * cm] for r in range(rm)]
        if rm == 1:
            return np.ascontiguousarray(ttnn.to_torch(row_shards[0]).float().numpy(), dtype=np.float32)
        p0 = ttnn.to_torch(row_shards[0]).float().numpy()
        want_shape = (rm * p0.shape[0],) + p0.shape[1:]
        if (
            out_buf is not None
            and isinstance(out_buf, np.ndarray)
            and out_buf.shape == want_shape
            and out_buf.dtype == np.float32
            and out_buf.flags.c_contiguous
        ):
            out = out_buf
        else:
            out = np.empty(want_shape, dtype=np.float32)
        k_sh = p0.shape[0]
        out[:k_sh] = p0

        def _copy_row(r: int) -> None:
            out[r * k_sh:(r + 1) * k_sh] = ttnn.to_torch(row_shards[r]).float().numpy()

        list(_get_d2h_pool().map(_copy_row, range(1, rm)))
        return out
    finally:
        if tmp_rm is not None and tmp_rm is not tt_tensor:
            ttnn.deallocate(tmp_rm)


def assert_mesh_consensus(tt_tensor, device=None, *, name: str = "") -> str:
    """Assert all ranks of a replicated MeshDevice tensor are bit-identical; return SHA-256[:16]."""
    import torch
    import ttnn

    dev = tt_tensor.device() if device is None else device
    if mesh_world(dev) <= 1:
        arr = ttnn.to_torch(tt_tensor).detach().cpu().contiguous()
        return hashlib.sha256(arr.numpy().tobytes()).hexdigest()[:16]

    shards = ttnn.get_device_tensors(tt_tensor)
    ref = ttnn.to_torch(shards[0]).detach().cpu().contiguous()
    for r in range(1, len(shards)):
        cur = ttnn.to_torch(shards[r]).detach().cpu().contiguous()
        if not torch.equal(ref, cur):
            diff = float((ref.float() - cur.float()).abs().max().item())
            label = f" ({name})" if name else ""
            raise AssertionError(
                f"MeshDevice consensus failure{label}: rank {r} differs from rank 0 (max_abs={diff:.3e})"
            )
    return hashlib.sha256(ref.numpy().tobytes()).hexdigest()[:16]


def stack_batches(batches: Sequence[Mapping[str, Any]], *, keys: Optional[Sequence[str]] = None) -> dict:
    """Concatenate ``world`` per-rank batch dicts along ``dim=0`` (recursively for nested dicts).

    Each rank's batch has shape ``[B, ...]`` (e.g. ``B=K`` for candidates or ``B=1`` for winners);
    the stacked batch has shape ``[world * B, ...]`` so batched PyTorch glue runs in one call and
    ``ShardTensorToMesh(mesh, dim=0)`` delivers rank ``r``'s exact ``[B, ...]`` slice to chip ``r``.
    When ``keys`` is given, only top-level keys in ``keys`` are stacked.
    """
    import torch

    if not batches:
        raise ValueError("stack_batches requires at least one batch")
    if keys is not None:
        key_set = set(keys)
        iter_keys = [k for k in batches[0].keys() if k in key_set]
    else:
        iter_keys = list(batches[0].keys())
    out: dict[str, Any] = {}
    for k in iter_keys:
        vals = [b[k] for b in batches]
        v0 = vals[0]
        if isinstance(v0, Mapping):
            out[k] = stack_batches(vals)
        elif torch.is_tensor(v0):
            if v0.dim() == 0:
                out[k] = torch.stack(vals, dim=0)
            else:
                out[k] = torch.cat(vals, dim=0)
        else:
            out[k] = v0
    return out


def unstack_leading(tensor_or_array, world: int) -> List[Any]:
    """Split a ``[world * B, ...]`` tensor/ndarray into ``world`` equal ``[B, ...]`` slices."""
    if world <= 0:
        raise ValueError(f"world must be > 0, got {world}")
    n0 = int(tensor_or_array.shape[0])
    if n0 % world != 0:
        raise ValueError(f"leading dim {n0} not divisible by world {world}")
    step = n0 // world
    return [tensor_or_array[r * step:(r + 1) * step] for r in range(world)]


class MeshBridge:
    """MeshDevice-aware host torch <-> device tape bridge for SPMD data-parallel steps.

    * ``up(h)`` uploads a ``[world * B, ...]`` host activation sharded along ``dim=0`` so chip
      ``r`` holds ``[B, ...]``. On backward, ``backward_ups()`` gathers ``[world * B, ...]`` grads
      via ``ConcatMeshToTensor(mesh, dim=0)`` so one batched ``torch.autograd.backward`` accumulates
      the exact rank-summed gradient into every host-glue parameter.
    * ``up_replicated(p)`` uploads a replicated model parameter ``[*p.shape]`` (such as
      ``pair_repr_builder``'s ``linear_out.weight`` / ``ln_out.weight``) to every chip. On backward,
      each chip's per-rank device gradient is gathered and summed across all ``world`` ranks before
      passing into ``torch.autograd.backward``.
    """

    def __init__(self, device, dtype=None):
        import ttnn

        self.device = device
        self.dtype = ttnn.bfloat16 if dtype is None else dtype
        self.world = mesh_world(device)
        self.ups: List[Tuple[Any, Any, bool]] = []  # (host_tensor, device_leaf, is_replicated)
        self.downs: List[Tuple[Any, Any]] = []

    def up(self, h, dtype=None):
        import torch
        import ttnn
        from .. import autograd as ag

        v = put_sharded(
            h.detach().to(torch.float32),
            self.device,
            dtype=dtype or self.dtype,
            layout=ttnn.TILE_LAYOUT,
        )
        leaf = ag.Tensor(v, requires_grad=h.requires_grad)
        if h.requires_grad:
            self.ups.append((h, leaf, False))
        return leaf

    def up_replicated(self, p, dtype=None):
        import torch
        import ttnn
        from .. import autograd as ag

        v = ttnn.from_torch(
            p.detach().to(torch.float32).contiguous(),
            dtype=dtype or self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        leaf = ag.Tensor(v, requires_grad=p.requires_grad)
        if p.requires_grad:
            self.ups.append((p, leaf, True))
        return leaf

    def backward_ups(self) -> None:
        """Consume all recorded ``up`` / ``up_replicated`` device gradients and backprop in one call."""
        import torch
        import ttnn

        active = [(h_t, d_t, is_rep) for h_t, d_t, is_rep in self.ups if d_t.grad is not None]
        if not active:
            self.ups.clear()
            self.downs.clear()
            return

        # Pass 1 (async): enqueue on-device untilize for all active grads before any host sync.
        prepared = []
        can_batch_rm = self.world > 1 and hasattr(ttnn, "get_device_tensors")
        for h_t, d_t, is_rep in active:
            g_dev = d_t.grad
            d_t.grad = None
            if can_batch_rm and _can_card_untilize(g_dev) and hasattr(g_dev, "cpu"):
                rm = ttnn.to_layout(g_dev, ttnn.ROW_MAJOR_LAYOUT)
                if rm is not g_dev:
                    ttnn.deallocate(g_dev)
                prepared.append((h_t, rm, is_rep, True))
            else:
                prepared.append((h_t, g_dev, is_rep, False))

        # Pass 2: bulk DMA + parallel shard extraction.
        host_leaves, host_grads = [], []
        for h_t, src, is_rep, is_rm in prepared:
            if is_rm:
                host_t = src.cpu()
                ttnn.deallocate(src)
                g_raw = _extract_host_shards(host_t, self.world)
            else:
                g_raw = read_sharded(src, self.device)
                ttnn.deallocate(src)
            if is_rep and self.world > 1:
                g_h = g_raw.float().reshape(self.world, *h_t.shape).sum(dim=0).to(h_t.dtype)
            else:
                g_h = g_raw.float().reshape(h_t.shape).to(h_t.dtype)
            host_leaves.append(h_t)
            host_grads.append(g_h)

        if host_leaves:
            torch.autograd.backward(host_leaves, host_grads)
        self.ups.clear()
        self.downs.clear()


def select_per_rank_candidate(t, win_indices: Sequence[int], device):
    """Select slice ``win_indices[r]`` along dim 0 on each chip ``r`` strictly on card.

    Handles both uniform winners (1-op ``ttnn.slice`` fast path) and heterogeneous per-rank
    winners across a ``MeshDevice`` without any host-device transfer of the candidate tensor
    and without relying on 4-D ``ttnn.sum(dim=0)`` permutes.
    """
    import torch
    import ttnn

    sh = [int(d) for d in t.shape]
    if len(set(win_indices)) == 1:
        w = int(win_indices[0])
        if sh[0] == 1 and w == 0:
            return ttnn.clone(t)
        return ttnn.slice(t, [w] + [0] * (len(sh) - 1), [w + 1] + sh[1:])

    k = sh[0]
    world = len(win_indices)
    if world != mesh_world(device):
        raise ValueError(f"win_indices length {world} != mesh_world {mesh_world(device)}")
    c = sh[-1]
    mask_shape = (world,) + (1,) * (len(sh) - 2) + (c,)
    acc = None
    for j in range(k):
        sl = ttnn.slice(t, [j] + [0] * (len(sh) - 1), [j + 1] + sh[1:])
        m_host = torch.zeros(mask_shape, dtype=torch.float32)
        for r, w in enumerate(win_indices):
            if int(w) == j:
                m_host[r].fill_(1.0)
        m_tt = put_sharded(m_host, device, dtype=t.dtype, layout=ttnn.TILE_LAYOUT)
        part = ttnn.multiply(sl, m_tt)
        ttnn.deallocate(sl)
        ttnn.deallocate(m_tt)
        if acc is None:
            acc = part
        else:
            nxt = ttnn.add(acc, part)
            ttnn.deallocate(acc)
            ttnn.deallocate(part)
            acc = nxt
    return acc


def can_project_target_on_device(cond_reg, target: str) -> bool:
    """True when every conditioning channel for ``target`` (``seq`` or ``pair``) uses a plain ``nn.Linear``."""
    import torch.nn as nn

    if cond_reg is None or not cond_reg.has_target(target):
        return False
    want_kind = "pair" if target == "pair" else "sequence"
    return all(
        ch.spec.kind == want_kind and isinstance(ch.projector, nn.Linear)
        for ch in cond_reg.channels_for(target)
    )


def can_project_pair_on_device(cond_reg) -> bool:
    """True when every ``pair`` conditioning channel uses a plain ``nn.Linear`` projector."""
    return can_project_target_on_device(cond_reg, "pair")


class DevicePairCondState:
    """Saved on-device inputs for SPMD linear conditioning backward (``pair`` or ``seq``)."""

    def __init__(self, dev, saved_channels, *, m_col_dev=None, m_row_dev=None, m_3d_dev=None, is_pair: bool = True):
        self.dev = dev
        self.saved_channels = saved_channels
        self.m_col_dev = m_col_dev
        self.m_row_dev = m_row_dev
        self.m_3d_dev = m_3d_dev
        self.is_pair = is_pair

    def deallocate(self) -> None:
        import ttnn

        for _, x_dev, _, _ in self.saved_channels:
            if x_dev is not None and x_dev.is_allocated():
                ttnn.deallocate(x_dev)
        self.saved_channels = []
        for t in (self.m_col_dev, self.m_row_dev, self.m_3d_dev):
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        self.m_col_dev = None
        self.m_row_dev = None
        self.m_3d_dev = None

    def backward(self, d_out) -> None:
        """Compute exact per-chip ``dW`` / ``db`` on device and accumulate into host ``nn.Linear`` grads."""
        import ttnn
        from .. import autograd as ag

        if not self.saved_channels:
            return
        world = mesh_world(self.dev)
        g_masked = d_out
        g_masked_owned = False
        if self.m_col_dev is not None and self.m_row_dev is not None:
            g1 = ttnn.multiply(d_out, self.m_col_dev)
            g_masked = ttnn.multiply(g1, self.m_row_dev)
            ttnn.deallocate(g1)
            g_masked_owned = True
        elif self.m_3d_dev is not None:
            g_masked = ttnn.multiply(d_out, self.m_3d_dev)
            g_masked_owned = True

        sh = [int(d) for d in g_masked.shape]
        out_dim = sh[-1]
        n_rows = 1
        for d in sh[:-1]:
            n_rows *= d
        cfg = ag.precise_config()

        # Pass 1 (async): enqueue all channel dW / db ops on-device without mid-loop host syncs.
        pending = []
        for ch, x_dev, in_dim, in_even in self.saved_channels:
            g = g_masked
            g_owned = False
            if ch.spec.scale != 1.0:
                g = ttnn.multiply(g_masked, float(ch.spec.scale))
                g_owned = True
            g_2d = ttnn.reshape(g, [n_rows, out_dim])
            dw_dev = None
            if ch.projector.weight.requires_grad:
                x_2d = ttnn.reshape(x_dev, [n_rows, in_even])
                x_cast = None
                if x_2d.dtype != g_2d.dtype:
                    x_cast = ttnn.typecast(x_2d, g_2d.dtype)
                dw_dev = ttnn.matmul(
                    g_2d,
                    x_cast if x_cast is not None else x_2d,
                    transpose_a=True,
                    dtype=ttnn.float32,
                    compute_kernel_config=cfg,
                )
                if x_cast is not None:
                    ttnn.deallocate(x_cast)
                ttnn.deallocate(x_2d)
            db_dev = None
            if ch.projector.bias is not None and ch.projector.bias.requires_grad:
                db_dev = ag._sum_leading(g, [1, out_dim])
            ttnn.deallocate(g_2d)
            if g_owned:
                ttnn.deallocate(g)
            pending.append((ch, in_dim, in_even, dw_dev, db_dev))

        if g_masked_owned:
            ttnn.deallocate(g_masked)
        self.deallocate()

        # Pass 2: read back all channel grads and accumulate on host.
        for ch, in_dim, in_even, dw_dev, db_dev in pending:
            if dw_dev is not None:
                dw_all = read_sharded(dw_dev, self.dev).float().reshape(world, out_dim, in_even)
                ttnn.deallocate(dw_dev)
                dw = dw_all.sum(dim=0)[:, :in_dim].to(ch.projector.weight.dtype)
                if ch.projector.weight.grad is None:
                    ch.projector.weight.grad = dw
                else:
                    ch.projector.weight.grad = ch.projector.weight.grad + dw
            if db_dev is not None:
                db_all = read_sharded(db_dev, self.dev).float().reshape(world, out_dim)
                ttnn.deallocate(db_dev)
                db = db_all.sum(dim=0).to(ch.projector.bias.dtype)
                if ch.projector.bias.grad is None:
                    ch.projector.bias.grad = db
                else:
                    ch.projector.bias.grad = ch.projector.bias.grad + db


def project_linear_conditioning_spmd(
    cond_reg,
    target: str,
    batch: Optional[Mapping[str, Any]],
    mask,
    dev,
    *,
    out_dtype,
    save_for_backward: bool = False,
    extracted: Optional[Mapping[str, Any]] = None,
):
    """Project all ``nn.Linear`` conditioning channels for ``target`` (``seq`` or ``pair``) on-device."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import ttnn

    channels = cond_reg.channels_for(target)
    if not channels:
        return None, None
    is_pair = (target == "pair")

    m_col_dev = None
    m_row_dev = None
    m_3d_dev = None
    if mask is not None:
        m = mask if torch.is_tensor(mask) else torch.as_tensor(np.asarray(mask))
        if not bool(torch.all(m == 1).item()):
            m_bf16 = m.detach().to(torch.bfloat16).contiguous()
            if is_pair and m_bf16.ndim == 2:
                m_col_dev = put_sharded(
                    m_bf16.unsqueeze(-1).unsqueeze(-1),
                    dev,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                )
                m_row_dev = put_sharded(
                    m_bf16.unsqueeze(1).unsqueeze(-1),
                    dev,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                )
            else:
                m_3d_dev = put_sharded(
                    m_bf16.unsqueeze(-1),
                    dev,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                )

    total = None
    saved_channels = []
    for ch in channels:
        if extracted is not None and ch.spec.name in extracted:
            x = extracted[ch.spec.name].detach()
        else:
            x = ch._extract(batch).detach()
        in_dim = int(x.shape[-1])
        in_even = in_dim + (in_dim & 1)
        x_bf16 = x.to(torch.bfloat16)
        if in_even != in_dim:
            x_bf16 = F.pad(x_bf16, (0, 1))
        x_rm = put_sharded(
            x_bf16.contiguous(),
            dev,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        x_dev = ttnn.tilize_with_zero_padding(x_rm)
        ttnn.deallocate(x_rm)

        w_t = ch.projector.weight.detach().to(torch.float32)
        if in_even != in_dim:
            w_t = F.pad(w_t, (0, 1))
        w_dev = ttnn.from_torch(
            w_t.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
        )
        b_dev = None
        if ch.projector.bias is not None:
            b_shape = (1, 1, 1, -1) if is_pair else (1, 1, -1)
            b_dev = ttnn.from_torch(
                ch.projector.bias.detach().to(torch.bfloat16).reshape(*b_shape).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
            )

        y = ttnn.linear(x_dev, w_dev, bias=b_dev, transpose_b=True, dtype=out_dtype)
        ttnn.deallocate(w_dev)
        if b_dev is not None:
            ttnn.deallocate(b_dev)

        if ch.spec.scale != 1.0:
            y_s = ttnn.multiply(y, float(ch.spec.scale))
            ttnn.deallocate(y)
            y = y_s
        if m_col_dev is not None and m_row_dev is not None:
            y1 = ttnn.multiply(y, m_col_dev)
            ttnn.deallocate(y)
            y = ttnn.multiply(y1, m_row_dev)
            ttnn.deallocate(y1)
        elif m_3d_dev is not None:
            y1 = ttnn.multiply(y, m_3d_dev)
            ttnn.deallocate(y)
            y = y1

        if total is None:
            total = y
        else:
            t_new = ttnn.add(total, y)
            ttnn.deallocate(total)
            ttnn.deallocate(y)
            total = t_new

        if save_for_backward:
            saved_channels.append((ch, x_dev, in_dim, in_even))
        else:
            ttnn.deallocate(x_dev)

    if save_for_backward:
        return total, DevicePairCondState(
            dev,
            saved_channels,
            m_col_dev=m_col_dev,
            m_row_dev=m_row_dev,
            m_3d_dev=m_3d_dev,
            is_pair=is_pair,
        )

    for t in (m_col_dev, m_row_dev, m_3d_dev):
        if t is not None and t.is_allocated():
            ttnn.deallocate(t)
    return total, None


def project_pair_conditioning_spmd(
    cond_reg,
    batch: Optional[Mapping[str, Any]],
    mask,
    dev,
    *,
    out_dtype,
    save_for_backward: bool = False,
    extracted: Optional[Mapping[str, Any]] = None,
):
    """Backward-compatible wrapper for ``project_linear_conditioning_spmd(..., target='pair')``."""
    return project_linear_conditioning_spmd(
        cond_reg,
        "pair",
        batch,
        mask,
        dev,
        out_dtype=out_dtype,
        save_for_backward=save_for_backward,
        extracted=extracted,
    )


