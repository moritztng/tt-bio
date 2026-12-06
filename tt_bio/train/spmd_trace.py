"""Device-resident SPMD MeshTrace & host-prep offload for multi-chip Blackhole Galaxy RFD4 training.

Why this exists (diagnosed on anx-glx 8x4, 32 chips):
  1. ``FDMeshCommandQueue::write_program_cmds_to_subgrid`` loops serially over all ``world`` chips
     on every ``ttnn`` op (~0.20 ms/op x ~10,000 ops/step = ~2.0 s pure serial host dispatch).
     ``FDMeshCommandQueue::enqueue_trace`` collapses an entire phase to 1 trace issue per chip
     (measured 22.28x speedup on a 100-matmul chain on 8x4, 20.31 ms -> 0.91 ms).
  2. Single-process SPMD runs ``glue.conditioning(32*K)`` and ``glue.init_repr_factory(32*K)``
     for all 32 ranks on the host CPU (~564 ms/step at depth=2). Moving ``cond_factory.linear_out``,
     ``transition_c_1``, ``transition_c_2``, and ``init_repr_factory.linear_out`` onto the 32 chips
     in parallel in exact fp32 HiFi4 eliminates ~520 ms/step with zero numerical regression.

All trace captures share a single fenced ``TraceScratch`` DRAM hole (default 512 MiB/bank =
4 GiB per 32 GiB BH chip), and all folded weights / masters are refreshed in-place so buffer
addresses remain invariant across steps. Opt-out via ``--no-spmd-trace`` for eager A/B parity.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import gc
import math
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import torch

DEVICE_GLUE_WEIGHTS: frozenset[str] = frozenset({
    "glue.init_repr_factory.linear_out.weight",
    "glue.cond_factory.linear_out.weight",
    "glue.transition_c_1.swish_linear.0.weight",
    "glue.transition_c_1.linear_out.weight",
    "glue.transition_c_2.swish_linear.0.weight",
    "glue.transition_c_2.linear_out.weight",
})


def _safe_dealloc(t, *, keep=None) -> None:
    """Deallocate ``t`` unless it is None or aliases ``keep``'s underlying device buffer."""
    if t is None:
        return
    if keep is not None:
        if t is keep:
            return
        try:
            if t.buffer_address() == keep.buffer_address():
                return
        except Exception:
            pass
    import ttnn
    try:
        if t.is_allocated():
            ttnn.deallocate(t)
    except Exception:
        pass


def _clear_capture_grads(dfolds: Any, held: dict[str, Any]) -> None:
    """Clear lingering ``leaf.grad`` and held activations after an aborted trace capture.

    If ``ag.backward`` throws (e.g. OOM inside ``TraceScratch``'s hole) before
    ``dfolds.tape_backward`` consumes parameter gradients, bound leaves retain
    ``.grad`` tensors inside the trace hole. When ``TraceScratch.release()``
    frees the hole, the next eager backward accumulates onto those dangling
    buffers and produces ``Infinity``/``NaN`` gradients. On a successful
    capture all grads are already ``None``, so this is a zero-cost no-op.
    """
    from .. import autograd as ag

    if dfolds is not None:
        for spec in getattr(dfolds, "specs", ()):
            leaf = ag.parameter_for(spec.handle)
            if leaf is not None and getattr(leaf, "grad", None) is not None:
                _safe_dealloc(getattr(leaf.grad, "value", leaf.grad))
                leaf.grad = None
    for k in ("s_leaf", "z_leaf"):
        leaf = held.get(k)
        if leaf is not None and getattr(leaf, "grad", None) is not None:
            _safe_dealloc(getattr(leaf.grad, "value", leaf.grad))
            leaf.grad = None
    for leaf in held.get("c_leaves") or ():
        if leaf is not None and getattr(leaf, "grad", None) is not None:
            _safe_dealloc(getattr(leaf.grad, "value", leaf.grad))
            leaf.grad = None
    for k in ("s_c", "z_c", "ca_t", "ll_t", "seq_t", "ins_t"):
        t = held.get(k)
        if t is not None:
            _safe_dealloc(getattr(t, "value", t))


def dram_compact_threshold_bytes(device: Any, *, margin_mib: int = 64) -> int | None:
    """Return the per-bank DRAM address above which a live tensor is fragmented."""
    if device is None:
        return None
    if hasattr(device, "get_dram_statistics"):
        try:
            st = device.get_dram_statistics()
            nb = max(1, int(device.num_dram_channels())) if hasattr(device, "num_dram_channels") else 1
            alloc_pb = int(st.total_allocated_bytes) // nb
            return alloc_pb + (int(margin_mib) << 20)
        except Exception:
            pass
    try:
        import ttnn

        mv = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        alloc_pb = int(getattr(mv, "total_bytes_allocated_per_bank", 0))
        if alloc_pb > 0:
            return alloc_pb + (int(margin_mib) << 20)
    except Exception:
        pass
    return None


def compact_high_dram_tensor(device: Any, tensor: Any, *, threshold: int | None = None) -> Any:
    """Relocate ``tensor`` into low DRAM if its buffer address sits above ``threshold``."""
    if tensor is None or not hasattr(tensor, "buffer_address"):
        return tensor
    thr = dram_compact_threshold_bytes(device) if threshold is None else threshold
    if thr is None:
        return tensor
    try:
        if int(tensor.buffer_address()) <= thr:
            return tensor
    except Exception:
        return tensor
    import ttnn

    nt = ttnn.clone(tensor)
    _safe_dealloc(tensor, keep=nt)
    return nt


def compact_high_dram_dict(device: Any, tensors: dict[Any, Any] | None, *, threshold: int | None = None) -> int:
    """Relocate fragmented tensors in ``tensors`` (descending address order) to maximize contiguous DRAM.

    During ``serial_accum > 1``, micro-step 0 warms eager kernels at full
    activation peak before trace capture, stranding float32 1D norm/bias grads
    in ``acc_dev_grads`` at high DRAM addresses (~1.3 GiB/bank) and shrinking
    ``largest_free_block`` before ``TraceScratch`` reserves its trace hole.
    Relocating those few tensors once before capture restores ~700+ MiB/bank of
    contiguous DRAM for ``win_pair`` trace capture.
    """
    if not tensors:
        return 0
    thr = dram_compact_threshold_bytes(device) if threshold is None else threshold
    if thr is None:
        return 0
    high: list[tuple[int, Any]] = []
    for k, v in tensors.items():
        if v is None or not hasattr(v, "buffer_address"):
            continue
        try:
            addr = int(v.buffer_address())
        except Exception:
            continue
        if addr > thr:
            high.append((addr, k))
    if not high:
        return 0
    import ttnn

    high.sort(reverse=True)
    moved = 0
    for _, k in high:
        v = tensors.get(k)
        if v is None:
            continue
        nt = ttnn.clone(v)
        _safe_dealloc(v, keep=nt)
        tensors[k] = nt
        moved += 1
    return moved


def _pad_last_32(x: torch.Tensor) -> torch.Tensor:
    rem = int(x.shape[-1]) % 32
    if rem == 0:
        return x
    pad = 32 - rem
    return torch.nn.functional.pad(x, (0, pad))


def _pad_cols_32_dev(w):
    """Pad a 2D ``[M, K]`` TILE_LAYOUT device tensor to ``[M, ceil32(K)]`` with literal 0.0.

    Routes through ROW_MAJOR so physical tile-edge lanes past ``K`` are guaranteed literal
    ``0.0`` even after in-place optimizer updates on ``opt.master``.
    """
    import ttnn

    m, k = int(w.shape[0]), int(w.shape[1])
    rem = k % 32
    if rem == 0:
        return w, False
    pad = 32 - rem
    rm = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
    rm_pad = ttnn.pad(rm, padding=((0, 0), (0, pad)), value=0.0)
    ttnn.deallocate(rm)
    tl_pad = ttnn.to_layout(rm_pad, ttnn.TILE_LAYOUT)
    ttnn.deallocate(rm_pad)
    return tl_pad, True


def _unpad_cols_dev(w_pad, orig_cols: int):
    """Strip column padding from a 2D ``[M, K_pad]`` TILE_LAYOUT tensor back to ``[M, orig_cols]``."""
    import ttnn

    m, k_pad = int(w_pad.shape[0]), int(w_pad.shape[1])
    if k_pad == orig_cols:
        return w_pad
    rm = ttnn.to_layout(w_pad, ttnn.ROW_MAJOR_LAYOUT)
    rm_sl = ttnn.slice(rm, [0, 0], [m, orig_cols])
    ttnn.deallocate(rm)
    tl = ttnn.to_layout(rm_sl, ttnn.TILE_LAYOUT)
    ttnn.deallocate(rm_sl)
    return tl


def _put_replicated_f32(t: torch.Tensor, device):
    import ttnn
    from .mesh_dp import mesh_world

    kw: dict[str, Any] = {
        "dtype": ttnn.float32,
        "layout": ttnn.TILE_LAYOUT,
        "device": device,
        "memory_config": ttnn.DRAM_MEMORY_CONFIG,
    }
    if mesh_world(device) > 1:
        kw["mesh_mapper"] = ttnn.ReplicateTensorToMesh(device)
    return ttnn.from_torch(t.detach().to(torch.float32).contiguous(), **kw)


def _accurate_sigmoid(g):
    """Exact fp32 sigmoid (avoids BH ``ttnn.silu``'s hardcoded ~2e-3 approx LUT)."""
    import ttnn

    mode = getattr(getattr(ttnn, "SigmoidMode", None), "Accurate", None)
    if mode is not None:
        return ttnn.sigmoid(g, mode=mode)
    return ttnn.sigmoid(g)


def _exact_f32_mm(a, b, *, transpose_a: bool = False, transpose_b: bool = False, cfg=None):
    """Exact fp32 matmul via bf16 hi+lo split (eliminates BH TF32 10-bit input truncation)."""
    import ttnn
    from .device_optim import _core_grid, _mm_cg, _split2_bf16

    ah, al = _split2_bf16(a)
    bh, bl = _split2_bf16(b)
    kw = dict(
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        dtype=ttnn.float32,
        compute_kernel_config=cfg,
        **_mm_cg(_core_grid(a.device())),
    )
    p0 = ttnn.matmul(ah, bh, **kw)
    p1 = ttnn.matmul(ah, bl, **kw)
    p2 = ttnn.matmul(al, bh, **kw)
    ttnn.deallocate(ah)
    ttnn.deallocate(al)
    ttnn.deallocate(bh)
    ttnn.deallocate(bl)
    s01 = ttnn.add(p0, p1)
    ttnn.deallocate(p0)
    ttnn.deallocate(p1)
    out = ttnn.add(s01, p2)
    ttnn.deallocate(s01)
    ttnn.deallocate(p2)
    return out


def can_offload_cond_init(glue) -> bool:
    """Return True if ``glue`` matches the standard RFD4 cond/init_repr structure for device offload."""
    try:
        cf = glue.cond_factory
        ir = glue.init_repr_factory
        t1 = glue.transition_c_1
        t2 = glue.transition_c_2
        if getattr(cf, "ret_zero", False) or getattr(ir, "ret_zero", False):
            return False
        if not isinstance(getattr(cf, "ln_out", None), torch.nn.Identity):
            return False
        if not isinstance(getattr(ir, "ln_out", None), torch.nn.Identity):
            return False
        if cf.linear_out.bias is not None or ir.linear_out.bias is not None:
            return False
        if len(cf.feat_creators) < 2:
            return False
        rem_cnt = sum(1 for fc in cf.feat_creators if type(fc).__name__ == "RecycleRemainingBatchFeat")
        if rem_cnt != 1:
            return False
        for tr in (t1, t2):
            if getattr(tr, "use_layer_norm", False):
                return False
            if tr.swish_linear[0].bias is not None or tr.linear_out.bias is not None:
                return False
        return True
    except Exception:
        return False


def _eval_factory_feats(factory, batch: dict, creators: Sequence[Any]) -> torch.Tensor:
    """Evaluate a subset of ``FeatureFactory.feat_creators`` and concatenate + padding-mask."""
    mask = batch["padding_mask"]
    n = int(mask.shape[-1])
    parts = []
    for fc in creators:
        feat = fc(batch)
        if feat.ndim == 2:
            feat = feat.reshape(feat.shape[0], 1, -1).expand(-1, n, -1)
        parts.append(feat)
    feats = torch.cat(parts, dim=-1)
    return factory.apply_padding_mask(feats, mask)


def _fc_expand(feat: torch.Tensor, n: int) -> torch.Tensor:
    if feat.ndim == 2:
        return feat.reshape(feat.shape[0], 1, -1).expand(-1, n, -1)
    return feat


class _OneFactorySplit:
    """Partition a ``FeatureFactory``'s creators into weight-free static vs trainable dynamic columns.

    Static creators (``0`` trainable parameters, excluding ``RecycleRemainingBatchFeat``) are
    safe to evaluate in a background prefetcher thread while the previous step runs on device.
    Dynamic creators (tiny ``nn.Embedding`` layers) run live on the main thread with current
    weights (and with autograd on the winner path).
    """

    def __init__(self, factory, *, exclude_last_recycle: bool = False):
        self.factory = factory
        self.exclude_last_recycle = bool(exclude_last_recycle)
        self.all_creators = list(factory.feat_creators)
        self.rem_creator = None
        if self.exclude_last_recycle:
            for fc in self.all_creators:
                if type(fc).__name__ == "RecycleRemainingBatchFeat":
                    self.rem_creator = fc
                    break
            if self.rem_creator is None and self.all_creators:
                self.rem_creator = self.all_creators[-1]
        self.creators = [fc for fc in self.all_creators if fc is not self.rem_creator]
        self.total_dim: int = 0
        self.rem_col0: int = 0
        self.rem_dim: int = 0
        self.static_specs: list[Tuple[Any, int, int]] = []   # (fc, col0, col1)
        self.dynamic_specs: list[Tuple[Any, int, int]] = []  # (fc, col0, col1)
        self.dynamic_cols: list[int] = []
        self._probed = False

    def ensure_probed(self, sample_batch: Mapping[str, Any]) -> None:
        if self._probed:
            return
        n = int(sample_batch["padding_mask"].shape[-1])
        col = 0
        with torch.no_grad():
            for fc in self.all_creators:
                if fc is self.rem_creator:
                    w = int(fc.get_dim()) if hasattr(fc, "get_dim") else int(fc.dim)
                    self.rem_col0 = col
                    self.rem_dim = w
                    col += w
                    continue
                out = _fc_expand(fc(sample_batch), n)
                w = int(out.shape[-1])
                has_params = any(p.requires_grad for p in fc.parameters()) or (len(list(fc.parameters())) > 0)
                if has_params:
                    self.dynamic_specs.append((fc, col, col + w))
                    self.dynamic_cols.extend(range(col, col + w))
                else:
                    self.static_specs.append((fc, col, col + w))
                col += w
        self.total_dim = col
        self._probed = True
        self._latent_static_cols: list[Tuple[int, int]] = []
        self._can_patch_latents: bool = False
        if isinstance(sample_batch.get("x_t"), Mapping) and "local_latents" in sample_batch["x_t"]:
            ll0 = sample_batch["x_t"]["local_latents"]
            alt_xt = dict(sample_batch["x_t"])
            alt_xt["local_latents"] = ll0 + 1.25
            alt_batch = dict(sample_batch)
            alt_batch["x_t"] = alt_xt
            n = int(sample_batch["padding_mask"].shape[1])
            ok = True
            with torch.no_grad():
                for fc, c0, c1 in self.static_specs:
                    _rng = torch.random.get_rng_state()
                    base_o = _fc_expand(fc(sample_batch), n)
                    torch.random.set_rng_state(_rng)
                    alt_o = _fc_expand(fc(alt_batch), n)
                    if not torch.equal(base_o, alt_o):
                        if type(fc).__name__ == "XtLocalLatentsSeqFeat":
                            self._latent_static_cols.append((c0, c1))
                        else:
                            ok = False
                for fc, _, _ in self.dynamic_specs:
                    _rng = torch.random.get_rng_state()
                    base_o = _fc_expand(fc(sample_batch), n)
                    torch.random.set_rng_state(_rng)
                    alt_o = _fc_expand(fc(alt_batch), n)
                    if not torch.equal(base_o, alt_o):
                        ok = False
            self._can_patch_latents = bool(ok)

    def can_patch_local_latents(self) -> bool:
        """True iff ``x_t['local_latents']`` enters only ``XtLocalLatentsSeqFeat`` static columns."""
        return bool(self._probed and self._can_patch_latents)

    def patch_local_latents_into(
        self,
        dst: torch.Tensor,
        xt_ll_all: torch.Tensor,
        mask_all: torch.Tensor,
    ) -> None:
        """Update only the ``XtLocalLatentsSeqFeat`` columns of precomputed ``dst`` in-place."""
        if not self._latent_static_cols:
            return
        with torch.no_grad():
            masked = self.factory.apply_padding_mask(xt_ll_all.to(torch.float32), mask_all)
            for c0, c1 in self._latent_static_cols:
                dst[:, :, c0:c1] = masked

    def build_static_template_into(self, batch: Mapping[str, Any], dst: torch.Tensor) -> None:
        """Write masked static columns directly into pre-allocated ``dst`` ([B, n, width] zeroed)."""
        self.ensure_probed(batch)
        mask = batch["padding_mask"]
        n = int(mask.shape[1])
        with torch.no_grad():
            for fc, c0, c1 in self.static_specs:
                feat = _fc_expand(fc(batch), n).to(torch.float32)
                dst[:, :, c0:c1] = feat
            dst[:, :, :self.total_dim] = self.factory.apply_padding_mask(dst[:, :, :self.total_dim], mask)

    def build_static_template(self, batch: Mapping[str, Any], *, pad_to: int = 0) -> torch.Tensor:
        """Compute ``[B, n, max(total_dim, pad_to)]`` float32 template with static columns filled and masked."""
        self.ensure_probed(batch)
        mask = batch["padding_mask"]
        b, n = int(mask.shape[0]), int(mask.shape[1])
        width = max(self.total_dim, int(pad_to))
        buf = torch.zeros((b, n, width), dtype=torch.float32)
        self.build_static_template_into(batch, buf)
        return buf

    def try_build_static_2d(self, batch: Mapping[str, Any], *, pad_to: int = 0) -> Optional[torch.Tensor]:
        """Return ``[B, max(total_dim, pad_to)]`` if every static creator is constant across valid tokens."""
        self.ensure_probed(batch)
        mask = batch["padding_mask"]
        b = int(mask.shape[0])
        m_bool = mask > 0.5
        first_idx = m_bool.to(torch.int64).argmax(dim=-1)
        b_idx = torch.arange(b, device=mask.device)
        ones_m = m_bool.any(dim=-1, keepdim=True).to(torch.float32)
        width = max(self.total_dim, int(pad_to))
        buf2 = torch.zeros((b, width), dtype=torch.float32)
        with torch.no_grad():
            for fc, c0, c1 in self.static_specs:
                f = fc(batch)
                if f.ndim == 2:
                    f2 = f.to(torch.float32)
                elif f.ndim == 3:
                    f0 = f[b_idx, first_idx]
                    if not bool(((f == f0.unsqueeze(1)) | (~m_bool.unsqueeze(-1))).all()):
                        return None
                    f2 = f0.to(torch.float32)
                else:
                    return None
                buf2[:, c0:c1] = f2
            buf2[:, :self.total_dim] *= ones_m
        return buf2

    def eval_dynamic(self, batch: Mapping[str, Any], *, grad: bool = False) -> Tuple[list[Tuple[torch.Tensor, int, int]], torch.Tensor]:
        """Evaluate ONLY the trainable dynamic creators; returns ``([(feat_i, c0, c1), ...], cat_dyn)``."""
        self.ensure_probed(batch)
        mask = batch["padding_mask"]
        n = int(mask.shape[1])
        ctx = torch.enable_grad() if grad else torch.no_grad()
        parts: list[Tuple[torch.Tensor, int, int]] = []
        with ctx:
            for fc, c0, c1 in self.dynamic_specs:
                feat = _fc_expand(fc(batch), n)
                if feat.dtype != torch.float32:
                    feat = feat.to(torch.float32)
                feat = self.factory.apply_padding_mask(feat, mask)
                parts.append((feat, c0, c1))
        if parts:
            cat_dyn = torch.cat([p[0] for p in parts], dim=-1)
        else:
            b = int(mask.shape[0])
            cat_dyn = torch.zeros((b, n, 0), dtype=torch.float32)
        return parts, cat_dyn

    def fill_into(self, template: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
        """Clone ``template`` (no-grad) and fill live dynamic columns -> exact full feature tensor."""
        out = template.clone()
        parts, _ = self.eval_dynamic(batch, grad=False)
        for feat, c0, c1 in parts:
            out[:, :, c0:c1] = feat
        return out

    def gather_matrix(self, pad_in: int) -> torch.Tensor:
        """Build static ``[pad_in, ceil32(len(dynamic_cols))]`` 0/1 gather matrix for device VJP."""
        d_dyn = len(self.dynamic_cols)
        d_pad = ((d_dyn + 31) // 32) * 32 if d_dyn > 0 else 32
        mat = torch.zeros((pad_in, d_pad), dtype=torch.float32)
        for j, src_col in enumerate(self.dynamic_cols):
            mat[src_col, j] = 1.0
        return mat


class FactoryStaticSplit:
    """Static/dynamic split for both ``glue.cond_factory`` and ``glue.init_repr_factory``."""

    def __init__(self, glue):
        self.glue = glue
        self.cf = _OneFactorySplit(glue.cond_factory, exclude_last_recycle=True)
        self.ir = _OneFactorySplit(glue.init_repr_factory, exclude_last_recycle=False)

    def ensure_probed(self, sample_batch: Mapping[str, Any]) -> None:
        self.cf.ensure_probed(sample_batch)
        self.ir.ensure_probed(sample_batch)


@dataclass
class PrefetchedStep:
    """Weight-free host features prefetched for a single upcoming SPMD step."""

    step_idx: int
    cf_static: Optional[torch.Tensor]     # [world*K, n, cf_pad] float32 (None when cf_static_2d holds)
    ir_static: torch.Tensor               # [world*K, n, ir_pad] float32 (masked, dyn cols=0)
    static_encs: Optional[list[dict]]     # per-rank ResidentPairBuilder.encode_static outputs
    pair_cond_feats: Optional[list[torch.Tensor]]  # per-rank [K, 512] float32 pair cond features
    cand_meta: dict                       # compact candidate scoring metadata (~12 small arrays)
    cf_static_2d: Optional[torch.Tensor] = None    # [world*K, cf_pad] when cf is row-constant
    pair_stacked: Optional[dict] = None            # pre-stacked uint32 pair index tensors
    cond_extracted: Optional[dict] = None          # pre-extracted raw conditioning tensors ([world, ...] if dedup else [world*K, ...])
    cond_extracted_dedup: Optional[dict] = None    # {name: bool} True when channel is K-invariant ([world, ...])
    stacked_bt: Optional[dict] = None              # pre-stacked [world, ...] batch dict when k_local == 1
    bg_s: float = 0.0                              # wall time spent inside background _compute / _compute_live


class _StaticPairSnapshot:
    """Picklable, weight-free CPU-only mirror of ``ResidentPairBuilder`` static encoding.

    Holds zero ``ttnn`` tensors and zero trainable parameters so it can run inside a
    spawned OS subprocess completely outside the main process's Python GIL.
    """

    def __init__(self, rp):
        self._bins_grid = rp._bins_grid.detach().cpu()
        self.large_oh = rp.large_oh
        self.small_oh = rp.small_oh
        self.scalar_meta = rp.scalar_meta
        self._n_bin = int(rp._n_bin)
        self.const_w = int(rp.const_w)
        self.misc_w = int(rp.misc_w)
        cf = rp.builder.cond_factory
        self._cf_creators = list(cf.feat_creators)
        self._cf_compact = bool(getattr(cf, "compact", False))
        self._cf_ret_zero = bool(getattr(cf, "ret_zero", False))
        self._can_pair_embed = bool(getattr(rp, "_can_pair_embed", False))
        self._fuse_small_oh = bool(getattr(rp, "_fuse_small_oh", False))
        self._n_scalar_states = int(getattr(rp, "_n_scalar_states", 1))
        self._embed_has_scalar = bool(getattr(rp, "_embed_has_scalar", False))
        self._embed_pack_bytes = int(getattr(rp, "_embed_pack_bytes", 0))
        self._embed_w_u32 = int(getattr(rp, "_embed_w_u32", 0))
        self._embed_shifts = getattr(rp, "_embed_shifts", None)

    def _apply_padding_mask(self, feats: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        if feats.ndim == 2:
            m = (padding_mask > 0.5).any(dim=-1, keepdim=True).to(feats.dtype)
            return feats * m
        return feats * padding_mask.to(feats.dtype).unsqueeze(-1)

    def extract_pair_cond_feats(self, batch: dict) -> Optional[torch.Tensor]:
        if self._cf_ret_zero or not self._cf_compact:
            return None
        with torch.no_grad():
            parts = [fc(batch) for fc in self._cf_creators]
            if not all(p.ndim == 2 for p in parts):
                return None
            feats = torch.cat(parts, dim=-1)
            return self._apply_padding_mask(feats, batch["padding_mask"])

    def encode_static(self, batch: dict):
        from .rfd4_pair import ResidentPairBuilder
        return ResidentPairBuilder.encode_static(self, batch)

    def _bins_step(self, batch: dict) -> torch.Tensor:
        from .rfd4_pair import ResidentPairBuilder
        return ResidentPairBuilder._bins_step(self, batch)

    def _pack_u32_from_pair_stacked(self, pair_stacked: dict, encs):
        from .rfd4_pair import ResidentPairBuilder
        return ResidentPairBuilder._pack_u32_from_pair_stacked(self, pair_stacked, encs)

    def _pack_u32_from_encs(self, encs):
        from .rfd4_pair import ResidentPairBuilder
        return ResidentPairBuilder._pack_u32_from_encs(self, encs)

    def _pack_u32_fields(self, u16_fields, world: int, total_elems: int):
        from .rfd4_pair import ResidentPairBuilder
        return ResidentPairBuilder._pack_u32_fields(self, u16_fields, world, total_elems)

    _slice_b1 = staticmethod(lambda batch: __import__("tt_bio.train.rfd4_pair", fromlist=["ResidentPairBuilder"]).ResidentPairBuilder._slice_b1(batch))
    _is_const_dedup = staticmethod(lambda batch, k: __import__("tt_bio.train.rfd4_pair", fromlist=["ResidentPairBuilder"]).ResidentPairBuilder._is_const_dedup(batch, k))


class _FullPairSnapshot(_StaticPairSnapshot):
    """Picklable CPU-only mirror of ``ResidentPairBuilder`` supporting ``encode_static_batch``.

    Lives in ``spmd_trace`` (never ``__main__``) so subprocess workers can unpickle it cleanly
    when the parent is launched via ``python -m tt_bio.train.rfd4_run``.
    """

    def __init__(self, rp):
        super().__init__(rp)
        self._can_pair_embed = bool(getattr(rp, "_can_pair_embed", False))
        self._embed_has_scalar = bool(getattr(rp, "_embed_has_scalar", False))
        self._embed_pack_bytes = int(getattr(rp, "_embed_pack_bytes", 0))
        self._embed_w_u32 = int(getattr(rp, "_embed_w_u32", 0))
        self._fuse_small_oh = bool(getattr(rp, "_fuse_small_oh", False))
        self._n_scalar_states = int(getattr(rp, "_n_scalar_states", 1))

    def encode_static_batch(self, rank_bts, *, stacked=None, force: bool = False):
        from .rfd4_pair import ResidentPairBuilder

        return ResidentPairBuilder.encode_static_batch(self, rank_bts, stacked=stacked, force=force)

    def _pack_u32_from_pair_stacked(self, pair_stacked: dict, encs):
        from .rfd4_pair import ResidentPairBuilder

        return ResidentPairBuilder._pack_u32_from_pair_stacked(self, pair_stacked, encs)

    def _pack_u32_fields(self, u16_fields, world: int, total_elems: int):
        from .rfd4_pair import ResidentPairBuilder

        return ResidentPairBuilder._pack_u32_fields(self, u16_fields, world, total_elems)

    @staticmethod
    def _direct_scalar_acc(*args, **kwargs):
        from .rfd4_pair import ResidentPairBuilder

        return ResidentPairBuilder._direct_scalar_acc(*args, **kwargs)


class _StaticOneFactorySnapshot:
    """Picklable, weight-free CPU mirror of ``_OneFactorySplit`` static evaluation."""

    def __init__(self, one: _OneFactorySplit):
        self.static_specs = list(one.static_specs)
        self.total_dim = int(one.total_dim)
        self._probed = bool(one._probed)

    def _apply_padding_mask(self, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return feat * mask.to(feat.dtype).unsqueeze(-1)

    def build_static_template_into(self, batch: Mapping[str, Any], out: torch.Tensor) -> None:
        mask = batch["padding_mask"]
        n = int(mask.shape[1])
        with torch.no_grad():
            for fc, c0, c1 in self.static_specs:
                feat = _fc_expand(fc(batch), n)
                if feat.dtype != torch.float32:
                    feat = feat.to(torch.float32)
                out[:, :, c0:c1] = feat
            out[:, :, :self.total_dim].mul_(mask.to(torch.float32).unsqueeze(-1))

    def build_static_template(self, batch: Mapping[str, Any], *, pad_to: int = 0) -> torch.Tensor:
        mask = batch["padding_mask"]
        b, n = int(mask.shape[0]), int(mask.shape[1])
        width = max(self.total_dim, int(pad_to))
        buf = torch.zeros((b, n, width), dtype=torch.float32)
        self.build_static_template_into(batch, buf)
        return buf

    def try_build_static_2d(self, batch: Mapping[str, Any], *, pad_to: int = 0) -> Optional[torch.Tensor]:
        mask = batch["padding_mask"]
        b = int(mask.shape[0])
        m_bool = mask > 0.5
        first_idx = m_bool.to(torch.int64).argmax(dim=-1)
        b_idx = torch.arange(b, device=mask.device)
        ones_m = m_bool.any(dim=-1, keepdim=True).to(torch.float32)
        width = max(self.total_dim, int(pad_to))
        buf2 = torch.zeros((b, width), dtype=torch.float32)
        with torch.no_grad():
            for fc, c0, c1 in self.static_specs:
                f = fc(batch)
                if f.ndim == 2:
                    f2 = f.to(torch.float32)
                elif f.ndim == 3:
                    f0 = f[b_idx, first_idx]
                    if not bool(((f == f0.unsqueeze(1)) | (~m_bool.unsqueeze(-1))).all()):
                        return None
                    f2 = f0.to(torch.float32)
                else:
                    return None
                buf2[:, c0:c1] = f2
            buf2[:, :self.total_dim] *= ones_m
        return buf2


def _prefetch_worker_main(init_bytes: bytes, req_conn, res_conn) -> None:
    """Persistent spawned subprocess for zero-GIL SPMD feature prefetching.

    Runs in its own OS process with its own Python GIL (never inherits UMD/PCIe fds),
    communicating via raw ``pickle`` bytes over OS pipes (zero ``/dev/shm`` fd churn).
    """
    import pickle as _pickle
    import sys as _sys
    import time as _time
    from concurrent.futures import ThreadPoolExecutor as _TPE

    try:
        # First load sys_path so custom feature-creator modules (e.g. RLT channels) resolve.
        meta = _pickle.loads(init_bytes)
        for p in meta["sys_path"]:
            if p not in _sys.path:
                _sys.path.append(p)
        cfg = _pickle.loads(meta["payload_bytes"])
        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)

        cf_snap: _StaticOneFactorySnapshot = cfg["cf_snap"]
        ir_snap: _StaticOneFactorySnapshot = cfg["ir_snap"]
        cf_pad_in: int = cfg["cf_pad_in"]
        ir_pad_in: int = cfg["ir_pad_in"]
        rp_snap: Optional[_StaticPairSnapshot] = cfg["rp_snap"]
        cond_reg = cfg["cond_reg"]
        n_workers: int = max(1, int(cfg.get("n_workers", 2)))
        live_cfg = cfg.get("live_cfg")
        live_adapter = None
        if live_cfg is not None:
            from .rfd4_data import RFD4BatchBridge
            live_adapter = RFD4BatchBridge(
                dataloader=(),
                ae_encoder=None,
                exploration_k=live_cfg["exploration_k"],
                seed=live_cfg["seed"],
                latent_dim=live_cfg["latent_dim"],
                sample_ae_noise=live_cfg["sample_ae_noise"],
                cycle=live_cfg["cycle"],
                depth_override=live_cfg["depth_override"],
            )

        from .rfd4_heads import extract_cand_score_meta
        inner = _TPE(max_workers=n_workers)
        res_conn.send_bytes(_pickle.dumps(("ok", None), protocol=_pickle.HIGHEST_PROTOCOL))
    except Exception as exc:
        try:
            res_conn.send_bytes(_pickle.dumps(("init_err", repr(exc)), protocol=_pickle.HIGHEST_PROTOCOL))
        except Exception:
            pass
        return

    def _compute_local(
        step_idx: int,
        rank_bts: Sequence[Mapping[str, Any]],
        *,
        stacked_all: Optional[Mapping[str, Any]] = None,
        skip_cand_meta: bool = False,
    ) -> PrefetchedStep:
        _tc0 = _time.perf_counter()
        world = len(rank_bts)
        k_local = int(rank_bts[0]["padding_mask"].shape[0])
        n_tok = int(rank_bts[0]["padding_mask"].shape[1])
        ir_static = torch.zeros((world * k_local, n_tok, ir_pad_in), dtype=torch.float32)

        def _one_rank(item):
            r_idx, b = item
            with torch.no_grad():
                cf_2d = cf_snap.try_build_static_2d(b, pad_to=cf_pad_in)
                cf_3d = None if cf_2d is not None else cf_snap.build_static_template(b, pad_to=cf_pad_in)
                ir_snap.build_static_template_into(b, ir_static[r_idx * k_local:(r_idx + 1) * k_local])
                st_enc = rp_snap.encode_static(b) if rp_snap is not None else None
                pcf = rp_snap.extract_pair_cond_feats(b) if rp_snap is not None else None
                ce = None
                if cond_reg is not None:
                    ce = {}
                    for ch in cond_reg._channels.values():
                        raw = ch._extract(b).detach()
                        if k_local > 1 and int(raw.shape[0]) == k_local and torch.equal(raw, raw[:1].expand_as(raw)):
                            ce[ch.spec.name] = (raw[:1], True)
                        else:
                            ce[ch.spec.name] = (raw, False)
                return cf_2d, cf_3d, st_enc, pcf, ce

        indexed = list(enumerate(rank_bts))
        rows = list(inner.map(_one_rank, indexed)) if world > 1 else [_one_rank(indexed[0])]

        if all(r[0] is not None for r in rows):
            cf_static_2d = torch.cat([r[0] for r in rows], dim=0)
            cf_static = None
        else:
            cf_static_2d = None
            cf_pieces = []
            for (_r_idx, b), r in zip(indexed, rows):
                if r[1] is not None:
                    cf_pieces.append(r[1])
                else:
                    mask_b = b["padding_mask"]
                    c3 = r[0].unsqueeze(1).expand(k_local, n_tok, cf_pad_in).clone()
                    c3[:, :, :cf_snap.total_dim] = cf_snap._apply_padding_mask(
                        c3[:, :, :cf_snap.total_dim], mask_b,
                    )
                    cf_pieces.append(c3)
            cf_static = torch.cat(cf_pieces, dim=0)

        static_encs = [r[2] for r in rows] if rp_snap is not None else None
        pair_cond_feats = [r[3] for r in rows] if rp_snap is not None else None

        pair_stacked = None
        if static_encs is not None and all(e is not None for e in static_encs):
            e0 = static_encs[0]
            nn2 = e0.n * e0.n
            dedup_all = all(e.dedup for e in static_encs)
            b_c = 1 if dedup_all else e0.k
            if not any(e.fallback_const is not None for e in static_encs):
                def _exp(t: torch.Tensor, e_dedup: bool) -> torch.Tensor:
                    if (not dedup_all) and e_dedup:
                        return t.expand(e0.k, *t.shape[1:]).contiguous()
                    return t

                oh_stacked = []
                for idx_pos, (kind, _) in enumerate(e0.idx_onehot):
                    st = torch.cat(
                        [_exp(e.idx_onehot[idx_pos][1], e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                        dim=0,
                    ).contiguous()
                    oh_stacked.append((kind, st))
                sc_stacked = None
                if rp_snap.misc_w > 0:
                    sc_stacked = torch.cat(
                        [_exp(e.idx_scalar, e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                        dim=0,
                    ).contiguous()
                bins_stacked = torch.cat(
                    [e.bins_step.reshape(1, e0.k * nn2) for e in static_encs], dim=0,
                ).contiguous()
                pair_stacked = {
                    "dedup_all": dedup_all,
                    "onehot": oh_stacked,
                    "scalar": sc_stacked,
                    "bins": bins_stacked,
                }
                if (
                    rp_snap is not None
                    and getattr(rp_snap, "_can_pair_embed", False)
                    and ((e0.k * nn2) % 32 == 0)
                ):
                    pair_stacked["packed_u32_full"] = rp_snap._pack_u32_from_pair_stacked(
                        pair_stacked, static_encs,
                    )

        cond_extracted = None
        cond_extracted_dedup = None
        if cond_reg is not None:
            cond_extracted = {}
            cond_extracted_dedup = {}
            for name in cond_reg.names:
                all_d = all(r[4][name][1] for r in rows)
                if all_d:
                    cond_extracted[name] = torch.cat([r[4][name][0] for r in rows], dim=0)
                    cond_extracted_dedup[name] = True
                else:
                    parts = [
                        (r[4][name][0].expand(k_local, *r[4][name][0].shape[1:]) if r[4][name][1] else r[4][name][0])
                        for r in rows
                    ]
                    cond_extracted[name] = torch.cat(parts, dim=0)
                    cond_extracted_dedup[name] = False
        cand_meta = None if (k_local == 1 or skip_cand_meta) else extract_cand_score_meta(rank_bts)
        return PrefetchedStep(
            step_idx=step_idx,
            cf_static=cf_static,
            ir_static=ir_static,
            static_encs=static_encs,
            pair_cond_feats=pair_cond_feats,
            cand_meta=cand_meta,
            cf_static_2d=cf_static_2d,
            pair_stacked=pair_stacked,
            cond_extracted=cond_extracted,
            cond_extracted_dedup=cond_extracted_dedup,
            stacked_bt=stacked_all,
            bg_s=round(_time.perf_counter() - _tc0, 5),
        )

    try:
        while True:
            try:
                raw_msg = req_conn.recv_bytes()
            except EOFError:
                break
            cmd = _pickle.loads(raw_msg)
            kind = cmd[0]
            if kind == "stop":
                break
            elif kind == "static":
                _, step_idx, rank_bts = cmd
                pref = _compute_local(step_idx, rank_bts)
                res_conn.send_bytes(_pickle.dumps(("ok", step_idx, pref), protocol=_pickle.HIGHEST_PROTOCOL))
            elif kind == "live":
                _, step_idx, raws, world, mbs, skip_cand_meta = cmd
                t0 = _time.perf_counter()
                if len(raws) > 1:
                    adapted = list(
                        inner.map(
                            lambda item: live_adapter.adapt_batch(
                                item[1], step=item[2], example_idx=item[3], name=item[0],
                            ),
                            raws,
                        )
                    )
                else:
                    ex_name, raw, c_step, c_idx = raws[0]
                    adapted = [live_adapter.adapt_batch(raw, step=c_step, example_idx=c_idx, name=ex_name)]
                if int(mbs) > 1:
                    from .rfd4_run import _single_pass_stack_rank_batches
                    r_bts_g, st_all = _single_pass_stack_rank_batches(
                        [it[1] for it in adapted], int(world), int(mbs),
                    )
                    rank_items = [
                        (
                            adapted[r * int(mbs)][0], r_bts_g[r], adapted[r * int(mbs)][2],
                            adapted[r * int(mbs)][3], adapted[r * int(mbs)][4],
                        )
                        for r in range(int(world))
                    ]
                else:
                    rank_items = adapted
                    st_all = None
                rank_bts = [it[1] for it in rank_items]
                pref = _compute_local(
                    step_idx, rank_bts, stacked_all=st_all, skip_cand_meta=bool(skip_cand_meta),
                )
                pref.bg_s = round(_time.perf_counter() - t0, 5)
                res_conn.send_bytes(
                    _pickle.dumps(("ok", step_idx, rank_items, pref), protocol=_pickle.HIGHEST_PROTOCOL)
                )
    except Exception as exc:
        try:
            res_conn.send_bytes(_pickle.dumps(("err", repr(exc)), protocol=_pickle.HIGHEST_PROTOCOL))
        except Exception:
            pass
    finally:
        inner.shutdown(wait=False)


class SPMDPrefetcher:
    """Multi-step ring-buffered background prefetcher for SPMD weight-free host features.

    Computes freshly from ``rank_bts`` on every step (zero cross-step batch caching), touches
    zero trainable weights and zero ``ttnn`` handles, and hides host DataLoader + feature
    extraction behind the pure-C++ ``replay_win_pair_bwd_fold`` + optimizer trace window with
    a configurable ``prefetch_depth`` ring buffer so rare DataLoader parse spikes never stall
    the mesh. A single FIFO background worker preserves exact sequential ``DataLoader`` order.
    """

    def __init__(
        self,
        factory_split: FactoryStaticSplit,
        *,
        res_pair=None,
        cond_reg=None,
        max_workers: Optional[int] = None,
        prefetch_depth: int = 4,
        live_bridge=None,
        use_process: Optional[bool] = None,
    ):
        self.factory_split = factory_split
        self.res_pair = res_pair
        self.cond_reg = cond_reg
        self.prefetch_depth = max(1, int(prefetch_depth))
        self._live_bridge = live_bridge
        if use_process is None:
            import os as _os
            _ev = _os.environ.get("TT_BIO_PREFETCH_PROC", "1").strip().lower()
            self._use_process = bool(
                live_bridge is not None
                and getattr(live_bridge, "ae_encoder", None) is None
                and _ev not in ("0", "false", "no", "off")
            )
        else:
            self._use_process = bool(use_process)
        self._n_workers = (
            4 if max_workers is None else max(1, int(max_workers))
        )
        self._inner = ThreadPoolExecutor(max_workers=self._n_workers)
        self._bg = ThreadPoolExecutor(max_workers=1)
        self._buf_lock = __import__("threading").Lock()
        self._proc_lock = __import__("threading").Lock()
        self._pending: dict[int, Future] = {}
        self._ir_bufs: Optional[list[torch.Tensor]] = None
        self._ir_buf_shape: Optional[tuple] = None
        self._cf_bufs: Optional[list[torch.Tensor]] = None
        self._cf_buf_shape: Optional[tuple] = None
        self._proc = None
        self._req_w = None
        self._res_r = None
        self._proc_failed = False
        self._proc_pending: Optional[Tuple[int, str]] = None

    def _ensure_process(self) -> bool:
        """Lazily spawn the isolated worker process once ``factory_split`` is probed."""
        if not self._use_process or self._proc_failed:
            return False
        if self._proc is not None and self._proc.is_alive():
            return True
        fs = self.factory_split
        if not (fs.cf._probed and fs.ir._probed):
            return False
        import multiprocessing as _mp
        import pickle as _pickle
        import sys as _sys

        try:
            cf_full_in = int(fs.glue.cond_factory.linear_out.weight.shape[1])
            ir_full_in = int(fs.glue.init_repr_factory.linear_out.weight.shape[1])
            live_cfg = None
            lb = self._live_bridge
            if lb is not None and lb.ae_encoder is None:
                live_cfg = {
                    "exploration_k": int(lb.exploration_k),
                    "seed": int(lb.seed),
                    "latent_dim": int(lb.latent_dim),
                    "sample_ae_noise": bool(lb.sample_ae_noise),
                    "cycle": bool(lb.cycle),
                    "depth_override": int(lb.depth_override),
                }
            payload = {
                "cf_snap": _StaticOneFactorySnapshot(fs.cf),
                "ir_snap": _StaticOneFactorySnapshot(fs.ir),
                "cf_pad_in": ((cf_full_in + 31) // 32) * 32,
                "ir_pad_in": ((ir_full_in + 31) // 32) * 32,
                "rp_snap": _StaticPairSnapshot(self.res_pair) if self.res_pair is not None else None,
                "cond_reg": self.cond_reg,
                "n_workers": self._n_workers,
                "live_cfg": live_cfg,
            }
            payload_bytes = _pickle.dumps(payload, protocol=_pickle.HIGHEST_PROTOCOL)
            init_bytes = _pickle.dumps(
                {"sys_path": list(_sys.path), "payload_bytes": payload_bytes},
                protocol=_pickle.HIGHEST_PROTOCOL,
            )
            ctx = _mp.get_context("spawn")
            req_r, req_w = ctx.Pipe(duplex=False)
            res_r, res_w = ctx.Pipe(duplex=False)
            proc = ctx.Process(
                target=_prefetch_worker_main,
                args=(init_bytes, req_r, res_w),
                daemon=True,
            )
            proc.start()
            req_r.close()
            res_w.close()
            status = _pickle.loads(res_r.recv_bytes())
            if status[0] != "ok":
                proc.terminate()
                proc.join(timeout=2.0)
                req_w.close()
                res_r.close()
                self._proc_failed = True
                return False
            self._proc = proc
            self._req_w = req_w
            self._res_r = res_r
            return True
        except Exception:
            self._proc_failed = True
            return False

    def _compute(
        self,
        step_idx: int,
        rank_bts: Sequence[Mapping[str, Any]],
        *,
        skip_cand_meta: bool = False,
        use_inner: bool = True,
        stacked_all: Optional[Mapping[str, Any]] = None,
    ) -> PrefetchedStep:
        import time as _time

        _tc0 = _time.perf_counter()
        self.factory_split.ensure_probed(rank_bts[0])
        fs = self.factory_split
        rp = self.res_pair
        cf_full_in = int(fs.glue.cond_factory.linear_out.weight.shape[1])
        ir_full_in = int(fs.glue.init_repr_factory.linear_out.weight.shape[1])
        cf_pad_in = ((cf_full_in + 31) // 32) * 32
        ir_pad_in = ((ir_full_in + 31) // 32) * 32

        world = len(rank_bts)
        k_local = int(rank_bts[0]["padding_mask"].shape[0])
        n_tok = int(rank_bts[0]["padding_mask"].shape[1])
        # Ring-buffer contiguous ir_static across steps (eliminates ~100 MB mmap/page-fault churn per step
        # while preventing aliasing across ``prefetch_depth`` queued steps + active step).
        ir_shape = (world * k_local, n_tok, ir_pad_in)
        n_slots = max(2, self.prefetch_depth + 2)
        with self._buf_lock:
            if self._ir_bufs is None or self._ir_buf_shape != ir_shape or len(self._ir_bufs) != n_slots:
                self._ir_bufs = [
                    torch.zeros(ir_shape, dtype=torch.float32)
                    for _ in range(n_slots)
                ]
                self._ir_buf_shape = ir_shape
            ir_static = self._ir_bufs[step_idx % len(self._ir_bufs)]
        ir_static.zero_()

        # Vectorized batched fast path across all `world` ranks (collapses 32x Python
        # feature-creator loops into single C++ PyTorch calls, releasing the Python GIL).
        if world > 1 and all(
            int(b["padding_mask"].shape[0]) == k_local and int(b["padding_mask"].shape[1]) == n_tok
            for b in rank_bts
        ):
            try:
                from .mesh_dp import stack_batches
                with torch.no_grad():
                    _tv0 = _time.perf_counter()
                    if stacked_all is None:
                        stacked_all = stack_batches(rank_bts)
                    _tv1 = _time.perf_counter()
                    cf_static_2d = fs.cf.try_build_static_2d(stacked_all, pad_to=cf_pad_in)
                    cf_static = None if cf_static_2d is not None else fs.cf.build_static_template(stacked_all, pad_to=cf_pad_in)
                    _tv2 = _time.perf_counter()
                    fs.ir.build_static_template_into(stacked_all, ir_static)
                    _tv3 = _time.perf_counter()

                    static_encs = None
                    pair_stacked = None
                    pair_cond_feats = None
                    if rp is not None:
                        batched_enc = rp.encode_static_batch(rank_bts, stacked=stacked_all) if hasattr(rp, "encode_static_batch") else None
                        if batched_enc is not None:
                            static_encs, pair_stacked = batched_enc
                        else:
                            static_encs = list(self._inner.map(rp.encode_static, rank_bts))
                        _tv4 = _time.perf_counter()
                        pcf_all = rp.extract_pair_cond_feats(stacked_all)
                        if pcf_all is not None:
                            pair_cond_feats = [pcf_all[r * k_local:(r + 1) * k_local] for r in range(world)]
                        else:
                            pair_cond_feats = [None] * world
                    else:
                        _tv4 = _tv3
                    _tv5 = _time.perf_counter()
                    import os as _os
                    if _os.environ.get("TT_BIO_PF_DEBUG") and step_idx in (0, 6, 7):
                        print(f"[PF_VEC] step={step_idx} threads={torch.get_num_threads()} stack={(_tv1-_tv0)*1e3:.1f}ms cf={(_tv2-_tv1)*1e3:.1f}ms ir={(_tv3-_tv2)*1e3:.1f}ms enc={(_tv4-_tv3)*1e3:.1f}ms pcf={(_tv5-_tv4)*1e3:.1f}ms enc_batched={batched_enc is not None if rp is not None else None}", flush=True)

                    cond_extracted = None
                    cond_extracted_dedup = None
                    if self.cond_reg is not None:
                        cond_extracted = {}
                        cond_extracted_dedup = {}
                        for name, ch in self.cond_reg._channels.items():
                            raw = ch._extract(stacked_all).detach()
                            if k_local > 1 and int(raw.shape[0]) == world * k_local:
                                v = raw.view(world, k_local, *raw.shape[1:])
                                if torch.equal(v, v[:, :1].expand_as(v)):
                                    cond_extracted[name] = v[:, 0].contiguous()
                                    cond_extracted_dedup[name] = True
                                    continue
                            cond_extracted[name] = raw
                            cond_extracted_dedup[name] = False

                    if static_encs is not None and pair_stacked is None and all(e is not None for e in static_encs):
                        e0 = static_encs[0]
                        nn2 = e0.n * e0.n
                        dedup_all = all(e.dedup for e in static_encs)
                        b_c = 1 if dedup_all else e0.k
                        if not any(e.fallback_const is not None for e in static_encs):
                            def _exp(t: torch.Tensor, e_dedup: bool) -> torch.Tensor:
                                if (not dedup_all) and e_dedup:
                                    return t.expand(e0.k, *t.shape[1:]).contiguous()
                                return t
                            oh_stacked = [
                                (
                                    kind,
                                    torch.cat(
                                        [_exp(e.idx_onehot[idx_pos][1], e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                                        dim=0,
                                    ).contiguous(),
                                )
                                for idx_pos, (kind, _) in enumerate(e0.idx_onehot)
                            ]
                            sc_stacked = None
                            if rp.misc_w > 0:
                                sc_stacked = torch.cat(
                                    [_exp(e.idx_scalar, e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                                    dim=0,
                                ).contiguous()
                            bins_stacked = torch.cat(
                                [e.bins_step.reshape(1, e0.k * nn2) for e in static_encs], dim=0,
                            ).contiguous()
                            pair_stacked = {
                                "dedup_all": dedup_all,
                                "onehot": oh_stacked,
                                "scalar": sc_stacked,
                                "bins": bins_stacked,
                            }
                            if (
                                getattr(rp, "_can_pair_embed", False)
                                and ((e0.k * nn2) % 32 == 0)
                            ):
                                if hasattr(rp, "_pack_u32_from_pair_stacked"):
                                    pair_stacked["packed_u32_full"] = rp._pack_u32_from_pair_stacked(pair_stacked, static_encs)
                                elif hasattr(rp, "_pack_u32_from_encs"):
                                    pair_stacked["packed_u32_full"] = rp._pack_u32_from_encs(static_encs)

                    if k_local == 1 or skip_cand_meta:
                        cand_meta = None
                    else:
                        from .rfd4_heads import extract_cand_score_meta
                        cand_meta = extract_cand_score_meta(rank_bts)
                    return PrefetchedStep(
                        step_idx=step_idx,
                        cf_static=cf_static,
                        ir_static=ir_static,
                        static_encs=static_encs,
                        pair_cond_feats=pair_cond_feats,
                        cand_meta=cand_meta,
                        cf_static_2d=cf_static_2d,
                        pair_stacked=pair_stacked,
                        cond_extracted=cond_extracted,
                        cond_extracted_dedup=cond_extracted_dedup,
                        stacked_bt=stacked_all if k_local == 1 else None,
                        bg_s=round(_time.perf_counter() - _tc0, 5),
                    )
            except Exception as _vec_exc:
                import os as _os
                if _os.environ.get("TT_BIO_PF_DEBUG"):
                    print(f"[PF_DEBUG] vec_fallback step={step_idx}: {type(_vec_exc).__name__}: {_vec_exc}", flush=True)
                ir_static.zero_()

        def _one_rank(item):
            r_idx, b = item
            with torch.no_grad():
                cf_2d = fs.cf.try_build_static_2d(b, pad_to=cf_pad_in)
                cf_3d = None if cf_2d is not None else fs.cf.build_static_template(b, pad_to=cf_pad_in)
                fs.ir.build_static_template_into(b, ir_static[r_idx * k_local:(r_idx + 1) * k_local])
                st_enc = rp.encode_static(b) if rp is not None else None
                pcf = rp.extract_pair_cond_feats(b) if rp is not None else None
                ce = None
                if self.cond_reg is not None:
                    ce = {}
                    for ch in self.cond_reg._channels.values():
                        raw = ch._extract(b).detach()
                        if k_local > 1 and int(raw.shape[0]) == k_local and torch.equal(raw, raw[:1].expand_as(raw)):
                            ce[ch.spec.name] = (raw[:1], True)
                        else:
                            ce[ch.spec.name] = (raw, False)
                return cf_2d, cf_3d, st_enc, pcf, ce

        indexed = list(enumerate(rank_bts))
        if world > 1 and use_inner:
            rows = list(self._inner.map(_one_rank, indexed))
        else:
            rows = [_one_rank(item) for item in indexed]
        _tc1 = _time.perf_counter()

        if all(r[0] is not None for r in rows):
            cf_static_2d = torch.cat([r[0] for r in rows], dim=0)
            cf_static = None
        else:
            cf_static_2d = None
            cf_pieces = []
            for (r_idx, b), r in zip(indexed, rows):
                if r[1] is not None:
                    cf_pieces.append(r[1])
                else:
                    mask_b = b["padding_mask"]
                    c3 = r[0].unsqueeze(1).expand(k_local, n_tok, cf_pad_in).clone()
                    c3[:, :, :fs.cf.total_dim] = fs.glue.cond_factory.apply_padding_mask(
                        c3[:, :, :fs.cf.total_dim], mask_b,
                    )
                    cf_pieces.append(c3)
            cf_static = torch.cat(cf_pieces, dim=0)

        static_encs = [r[2] for r in rows] if rp is not None else None
        pair_cond_feats = [r[3] for r in rows] if rp is not None else None

        # Pre-stack uint32 pair index tensors in background so candidates_spmd does zero host torch.cat.
        pair_stacked = None
        if static_encs is not None and all(e is not None for e in static_encs):
            e0 = static_encs[0]
            nn2 = e0.n * e0.n
            dedup_all = all(e.dedup for e in static_encs)
            b_c = 1 if dedup_all else e0.k
            if not any(e.fallback_const is not None for e in static_encs):
                def _exp(t: torch.Tensor, e_dedup: bool) -> torch.Tensor:
                    if (not dedup_all) and e_dedup:
                        return t.expand(e0.k, *t.shape[1:]).contiguous()
                    return t

                oh_stacked = []
                for idx_pos, (kind, _) in enumerate(e0.idx_onehot):
                    st = torch.cat(
                        [_exp(e.idx_onehot[idx_pos][1], e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                        dim=0,
                    ).contiguous()
                    oh_stacked.append((kind, st))
                sc_stacked = None
                if rp.misc_w > 0:
                    sc_stacked = torch.cat(
                        [_exp(e.idx_scalar, e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                        dim=0,
                    ).contiguous()
                bins_stacked = torch.cat(
                    [e.bins_step.reshape(1, e0.k * nn2) for e in static_encs], dim=0,
                ).contiguous()
                pair_stacked = {
                    "dedup_all": dedup_all,
                    "onehot": oh_stacked,
                    "scalar": sc_stacked,
                    "bins": bins_stacked,
                }
                if (
                    getattr(rp, "_can_pair_embed", False)
                    and ((e0.k * nn2) % 32 == 0)
                ):
                    if hasattr(rp, "_pack_u32_from_pair_stacked"):
                        pair_stacked["packed_u32_full"] = rp._pack_u32_from_pair_stacked(pair_stacked, static_encs)
                    elif hasattr(rp, "_pack_u32_from_encs"):
                        pair_stacked["packed_u32_full"] = rp._pack_u32_from_encs(static_encs)

        _tc2 = _time.perf_counter()
        cond_extracted = None
        cond_extracted_dedup = None
        if self.cond_reg is not None:
            cond_extracted = {}
            cond_extracted_dedup = {}
            for name in self.cond_reg.names:
                all_d = all(r[4][name][1] for r in rows)
                if all_d:
                    cond_extracted[name] = torch.cat([r[4][name][0] for r in rows], dim=0)
                    cond_extracted_dedup[name] = True
                else:
                    parts = [
                        (r[4][name][0].expand(k_local, *r[4][name][0].shape[1:]) if r[4][name][1] else r[4][name][0])
                        for r in rows
                    ]
                    cond_extracted[name] = torch.cat(parts, dim=0)
                    cond_extracted_dedup[name] = False
        _tc3 = _time.perf_counter()
        if k_local == 1 or skip_cand_meta:
            cand_meta = None
        else:
            from .rfd4_heads import extract_cand_score_meta
            cand_meta = extract_cand_score_meta(rank_bts)
        _tc4 = _time.perf_counter()
        return PrefetchedStep(
            step_idx=step_idx,
            cf_static=cf_static,
            ir_static=ir_static,
            static_encs=static_encs,
            pair_cond_feats=pair_cond_feats,
            cand_meta=cand_meta,
            cf_static_2d=cf_static_2d,
            pair_stacked=pair_stacked,
            cond_extracted=cond_extracted,
            cond_extracted_dedup=cond_extracted_dedup,
            bg_s=round(_tc4 - _tc0, 5),
        )

    def submit(self, step_idx: int, rank_bts: Sequence[Mapping[str, Any]]) -> None:
        if step_idx in self._pending:
            return
        self._pending[step_idx] = self._bg.submit(self._compute, step_idx, rank_bts)

    def get(self, step_idx: int, rank_bts: Sequence[Mapping[str, Any]]) -> PrefetchedStep:
        fut = self._pending.pop(step_idx, None)
        if fut is not None:
            return fut.result()
        return self._compute(step_idx, rank_bts)

    def _compute_live(
        self,
        step_idx: int,
        fetch_fn,
        *,
        raws_fn=None,
        world: int = 0,
        mbs: int = 1,
        skip_cand_meta: bool = False,
    ) -> Tuple[list, PrefetchedStep]:
        import os as _os
        import pickle as _pickle
        import time as _time

        t0 = _time.perf_counter()
        if raws_fn is not None and self._use_process and self._ensure_process():
            raws = raws_fn()
            t_raw = _time.perf_counter()
            try:
                with self._proc_lock:
                    self._req_w.send_bytes(
                        _pickle.dumps(
                            ("live", int(step_idx), raws, int(world), int(mbs), bool(skip_cand_meta)),
                            protocol=_pickle.HIGHEST_PROTOCOL,
                        )
                    )
                    resp = _pickle.loads(self._res_r.recv_bytes())
                if resp[0] == "ok":
                    _, _, rank_items, pref = resp
                    t_end = _time.perf_counter()
                    pref.bg_s = round(t_end - t0, 5)
                    if _os.environ.get("TT_BIO_PF_DEBUG"):
                        print(
                            f"[PF_DEBUG] proc step={step_idx} raws={(t_raw-t0)*1e3:.1f}ms "
                            f"rpc={(t_end-t_raw)*1e3:.1f}ms total={(t_end-t0)*1e3:.1f}ms",
                            flush=True,
                        )
                    return rank_items, pref
                raise RuntimeError(f"prefetch worker error: {resp!r}")
            except Exception as exc:
                self._proc_failed = True
                if _os.environ.get("TT_BIO_PF_DEBUG"):
                    print(f"[PF_DEBUG] proc fallback step={step_idx}: {exc!r}", flush=True)
                # Fall back in-process using the ALREADY-dequeued raws (never re-pull from DataLoader).
                lb = self._live_bridge
                adapted = list(
                    self._inner.map(
                        lambda item: lb.adapt_batch(
                            item[1], step=item[2], example_idx=item[3], name=item[0],
                        ),
                        raws,
                    )
                )
                if int(mbs) > 1:
                    from .rfd4_run import _single_pass_stack_rank_batches
                    r_bts_g, st_all = _single_pass_stack_rank_batches(
                        [it[1] for it in adapted], int(world), int(mbs),
                    )
                    rank_items = [
                        (
                            adapted[r * int(mbs)][0], r_bts_g[r], adapted[r * int(mbs)][2],
                            adapted[r * int(mbs)][3], adapted[r * int(mbs)][4],
                        )
                        for r in range(int(world))
                    ]
                else:
                    rank_items = adapted
                    st_all = None
                rank_bts = [it[1] for it in rank_items]
                pref = self._compute(
                    step_idx, rank_bts, skip_cand_meta=bool(skip_cand_meta), stacked_all=st_all,
                )
                pref.bg_s = round(_time.perf_counter() - t0, 5)
                return rank_items, pref

        fetched = fetch_fn(self._inner)
        if isinstance(fetched, tuple) and len(fetched) == 2 and isinstance(fetched[1], Mapping):
            rank_items, stacked_all = fetched
        else:
            rank_items, stacked_all = fetched, None
        t1 = _time.perf_counter()
        rank_bts = [it[1] for it in rank_items]
        pref = self._compute(step_idx, rank_bts, skip_cand_meta=bool(skip_cand_meta), stacked_all=stacked_all)
        t2 = _time.perf_counter()
        pref.bg_s = round(t2 - t0, 5)
        if _os.environ.get("TT_BIO_PF_DEBUG"):
            print(f"[PF_DEBUG] step={step_idx} fetch={(t1-t0)*1e3:.1f}ms compute={(t2-t1)*1e3:.1f}ms total={(t2-t0)*1e3:.1f}ms", flush=True)
        return rank_items, pref

    def submit_live(
        self,
        step_idx: int,
        fetch_fn,
        *,
        raws_fn=None,
        world: int = 0,
        mbs: int = 1,
        skip_cand_meta: bool = False,
    ) -> None:
        if step_idx in self._pending:
            return
        self._pending[step_idx] = self._bg.submit(
            self._compute_live,
            step_idx,
            fetch_fn,
            raws_fn=raws_fn,
            world=world,
            mbs=mbs,
            skip_cand_meta=skip_cand_meta,
        )

    def get_live(
        self,
        step_idx: int,
        fetch_fn,
        *,
        raws_fn=None,
        world: int = 0,
        mbs: int = 1,
        skip_cand_meta: bool = False,
    ) -> Tuple[list, PrefetchedStep]:
        fut = self._pending.pop(step_idx, None)
        if fut is not None:
            return fut.result()
        return self._compute_live(
            step_idx,
            fetch_fn,
            raws_fn=raws_fn,
            world=world,
            mbs=mbs,
            skip_cand_meta=skip_cand_meta,
        )

    def submit_raw(self, step_idx: int, prep_fn) -> None:
        if step_idx in self._pending:
            return
        self._pending[step_idx] = self._bg.submit(prep_fn)

    def get_raw(self, step_idx: int, prep_fn):
        fut = self._pending.pop(step_idx, None)
        if fut is not None:
            return fut.result()
        return prep_fn()

    def clear(self) -> None:
        """Discard any in-flight/cached prefetched steps (e.g. after elastic ring_shrink re-sharding)."""
        for fut in list(self._pending.values()):
            fut.cancel()
        self._pending.clear()
        with self._proc_lock:
            if self._proc_pending is not None and self._res_r is not None:
                try:
                    self._res_r.recv_bytes()
                except Exception:
                    pass
                self._proc_pending = None

    def close(self) -> None:
        for fut in list(self._pending.values()):
            try:
                fut.cancel()
                if not fut.cancelled():
                    fut.result(timeout=5.0)
            except Exception:
                pass
        self._pending.clear()
        if self._proc is not None:
            try:
                import pickle as _pickle
                if self._req_w is not None:
                    self._req_w.send_bytes(_pickle.dumps(("stop",), protocol=_pickle.HIGHEST_PROTOCOL))
            except Exception:
                pass
            try:
                self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=2.0)
            except Exception:
                pass
            for conn in (self._req_w, self._res_r):
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
            self._proc = None
            self._req_w = None
            self._res_r = None
        self._bg.shutdown(wait=False)
        self._inner.shutdown(wait=False)


def _transition_bwd_torch(
    d_out: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch analytical reference VJP of masked SwiGLU Transition (for CPU unit tests)."""
    d_out_m = d_out * mask if mask is not None else d_out
    h = x @ w1.T
    half = w1.shape[0] // 2
    a, g = h[..., :half], h[..., half:]
    sig = torch.sigmoid(g)
    sg = g * sig
    sw = sg * a
    d_out_2d = d_out_m.reshape(-1, d_out_m.shape[-1])
    sw_2d = sw.reshape(-1, sw.shape[-1])
    dw2 = d_out_2d.T @ sw_2d
    d_sw = d_out_m @ w2
    d_a = d_sw * sg
    d_sg = d_sw * a
    d_g = d_sg * (sig + sg * (1.0 - sig))
    d_h = torch.cat([d_a, d_g], dim=-1)
    d_h_2d = d_h.reshape(-1, d_h.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    dw1 = d_h_2d.T @ x_2d
    dx = d_h @ w1
    return dx, dw1, dw2


def _eval_dynamic_only(
    split: _OneFactorySplit,
    rank_bts: Sequence[Mapping[str, Any]],
    template: torch.Tensor,
    pool=None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Fill ONLY the trainable dynamic columns into ``template`` (no-grad, ~5 ms for B=32*K)."""
    out = template if inplace else template.clone()
    if not split.dynamic_specs:
        return out

    off = 0
    for b in rank_bts:
        k = int(b["padding_mask"].shape[0])
        parts, _ = split.eval_dynamic(b, grad=False)
        for feat, c0, c1 in parts:
            out[off:off + k, :, c0:c1] = feat
        off += k
    return out


def cand_conds_and_s0_device(
    glue,
    rank_bts: Sequence[Mapping[str, Any]],
    mk_tok,
    step_depth: int,
    trunk_dtype,
    device,
    *,
    pool=None,
    dev_masters: Optional[Mapping[str, Any]] = None,
    prefetched: Optional[PrefetchedStep] = None,
    factory_split: Optional[FactoryStaticSplit] = None,
    need_s0: bool = True,
    skip_last_cond: bool = False,
    tracer: Optional["SPMDMeshTracer"] = None,
) -> Tuple[Any, list[Any]]:
    """Compute grad-off candidate ``(s0_tt, ck_tt)`` directly on ``device`` in exact fp32 HiFi4.

    When ``prefetched`` + ``factory_split`` are supplied, reuses the prefetched weight-free static
    templates and evaluates ONLY the 5 tiny trainable embeddings (~4 ms vs ~168 ms). Reuses live
    device-resident ``dev_masters`` for all 6 projection/transition weights (zero host upload and
    zero stale CPU weight copies when ``DeviceWinnerGlue`` owns those weights).
    """
    import ttnn
    from .. import autograd as ag
    from .mesh_dp import put_sharded

    cf = glue.cond_factory
    ir = glue.init_repr_factory
    t1 = glue.transition_c_1
    t2 = glue.transition_c_2
    rem_idx = next(
        (i for i, fc in enumerate(cf.feat_creators) if type(fc).__name__ == "RecycleRemainingBatchFeat"),
        len(cf.feat_creators) - 1,
    )
    rem_creator = cf.feat_creators[rem_idx]
    rem_dim = int(rem_creator.get_dim()) if hasattr(rem_creator, "get_dim") else int(rem_creator.dim)
    rem_col0 = 0
    if factory_split is not None:
        factory_split.ensure_probed(rank_bts[0])
        rem_col0 = factory_split.cf.rem_col0

    cf_full_dim = int(cf.linear_out.weight.shape[1])
    cf_pad_dim = ((cf_full_dim + 31) // 32) * 32
    k_local = int(rank_bts[0]["padding_mask"].shape[0])
    n_tok = int(rank_bts[0]["padding_mask"].shape[1])
    world = len(rank_bts)

    cf_base_2d: Optional[torch.Tensor] = None
    cf_base_h: Optional[torch.Tensor] = None
    if prefetched is not None and factory_split is not None:
        base_dim = factory_split.cf.total_dim
        ir_feat_h = (
            _eval_dynamic_only(factory_split.ir, rank_bts, prefetched.ir_static, pool=pool, inplace=True)
            if need_s0 else None
        )
        if prefetched.cf_static_2d is not None:
            # Verify the tiny trainable dynamic cf creator(s) are also row-constant across valid tokens.
            cf_2d = prefetched.cf_static_2d.clone()
            if int(cf_2d.shape[-1]) < cf_pad_dim:
                cf_2d = torch.nn.functional.pad(cf_2d, (0, cf_pad_dim - int(cf_2d.shape[-1])))
            dyn_row_const = True
            if factory_split.cf.dynamic_specs:
                if prefetched.stacked_bt is not None:
                    mask_all = prefetched.stacked_bt["padding_mask"]
                    m_bool = mask_all > 0.5
                    first_idx = m_bool.to(torch.int64).argmax(dim=-1)
                    b_tot = int(mask_all.shape[0])
                    k_idx = torch.arange(b_tot, device=mask_all.device)
                    ones_m = m_bool.any(dim=-1, keepdim=True).to(torch.float32)
                    parts, _ = factory_split.cf.eval_dynamic(prefetched.stacked_bt, grad=False)
                    for feat, c0, c1 in parts:
                        f0 = feat[k_idx, first_idx]
                        if not bool(((feat == f0.unsqueeze(1)) | (~m_bool.unsqueeze(-1))).all()):
                            dyn_row_const = False
                            break
                        cf_2d[:, c0:c1] = f0 * ones_m
                else:
                    off = 0
                    for b in rank_bts:
                        k_b = int(b["padding_mask"].shape[0])
                        mask_b = b["padding_mask"]
                        m_bool = mask_b > 0.5
                        first_idx = m_bool.to(torch.int64).argmax(dim=-1)
                        k_idx = torch.arange(k_b, device=mask_b.device)
                        ones_m = m_bool.any(dim=-1, keepdim=True).to(torch.float32)
                        parts, _ = factory_split.cf.eval_dynamic(b, grad=False)
                        for feat, c0, c1 in parts:
                            f0 = feat[k_idx, first_idx]
                            if not bool(((feat == f0.unsqueeze(1)) | (~m_bool.unsqueeze(-1))).all()):
                                dyn_row_const = False
                                break
                            cf_2d[off:off + k_b, c0:c1] = f0 * ones_m
                        if not dyn_row_const:
                            break
                        off += k_b
            if dyn_row_const:
                cf_base_2d = cf_2d
            else:
                # Rare fallback: materialize 3D cf_base_h from cf_static_2d + dynamic parts.
                mask_all = torch.cat([b["padding_mask"] for b in rank_bts], dim=0)
                c3 = prefetched.cf_static_2d.unsqueeze(1).expand(world * k_local, n_tok, int(prefetched.cf_static_2d.shape[-1])).clone()
                c3[:, :, :base_dim] = cf.apply_padding_mask(c3[:, :, :base_dim], mask_all)
                cf_base_h = _eval_dynamic_only(factory_split.cf, rank_bts, c3, pool=pool, inplace=True)
        else:
            cf_base_h = _eval_dynamic_only(factory_split.cf, rank_bts, prefetched.cf_static, pool=pool, inplace=True)
    else:
        ir_creators = list(ir.feat_creators)

        def _extract_rank(b: Mapping[str, Any]):
            with torch.no_grad():
                n_b = int(b["padding_mask"].shape[-1])
                b_sz = int(b["padding_mask"].shape[0])
                parts = []
                for idx_fc, fc in enumerate(cf.feat_creators):
                    if idx_fc == rem_idx:
                        parts.append(torch.zeros((b_sz, n_b, rem_dim), dtype=torch.float32))
                    else:
                        parts.append(_fc_expand(fc(b), n_b).to(torch.float32))
                cf_b = cf.apply_padding_mask(torch.cat(parts, dim=-1), b["padding_mask"]).to(torch.float32)
                ir_b = _eval_factory_feats(ir, b, ir_creators).to(torch.float32)
                return cf_b, ir_b

        if pool is not None and len(rank_bts) > 1:
            extracted = list(pool.map(_extract_rank, rank_bts))
        else:
            extracted = [_extract_rank(b) for b in rank_bts]

        cf_base_h = torch.cat([x[0] for x in extracted], dim=0)
        ir_feat_h = torch.cat([x[1] for x in extracted], dim=0)
        base_dim = int(cf_base_h.shape[-1])
        if factory_split is None:
            with torch.no_grad():
                n0 = int(rank_bts[0]["padding_mask"].shape[-1])
                rem_col0 = sum(int(_fc_expand(fc(rank_bts[0]), n0).shape[-1]) for fc in cf.feat_creators[:rem_idx])

    ir_feat_pad = _pad_last_32(ir_feat_h) if need_s0 else None

    cfg = ag.precise_config()
    m_f32 = None
    m_f32_owned = False
    if mk_tok is not None:
        if mk_tok.dtype == ttnn.float32:
            m_f32 = mk_tok
        else:
            m_f32 = ttnn.typecast(mk_tok, ttnn.float32)
            m_f32_owned = True

    def _w_or_put(master_key: str, host_t: torch.Tensor, *, pad32: bool = False):
        if dev_masters is not None and master_key in dev_masters:
            w = dev_masters[master_key]
            if pad32:
                return _pad_cols_32_dev(w)
            return w, False
        ht = host_t.detach().to(torch.float32)
        if pad32:
            ht = _pad_last_32(ht)
        return _put_replicated_f32(ht, device), True

    with ag.no_grad():
        # 1. s0_tt = (ir_feat @ W_ir^T) * mask
        if need_s0:
            ir_tt = put_sharded(ir_feat_pad, device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            w_ir_tt, own_w_ir = _w_or_put("glue.init_repr_factory.linear_out.weight", ir.linear_out.weight, pad32=True)
            s0_tt = _exact_f32_mm(ir_tt, w_ir_tt, transpose_b=True, cfg=cfg)
            ttnn.deallocate(ir_tt)
            if own_w_ir:
                ttnn.deallocate(w_ir_tt)
            if m_f32 is not None:
                s0_m = ttnn.multiply(s0_tt, m_f32)
                ttnn.deallocate(s0_tt)
                s0_tt = s0_m
        else:
            s0_tt = None

        # 2. Conditioning for all recycle cycles
        rem_seq = [None]
        for cyc in range(1, int(step_depth)):
            rem_seq.append(int(step_depth) - cyc - 1 if glue.condition_on_recycle_remaining else None)
        if skip_last_cond:
            rem_seq = rem_seq[:-1]
        if not rem_seq:
            if m_f32_owned and m_f32 is not None:
                ttnn.deallocate(m_f32)
            return s0_tt, []

        _cc_wkeys = (
            "glue.cond_factory.linear_out.weight",
            "glue.transition_c_1.swish_linear.0.weight",
            "glue.transition_c_1.linear_out.weight",
            "glue.transition_c_2.swish_linear.0.weight",
            "glue.transition_c_2.linear_out.weight",
        )
        _cc_u_max = 32

        dummy_b = {
            "padding_mask": rank_bts[0]["padding_mask"][:1, :1],
            "x_t": {"bb_ca": rank_bts[0]["x_t"]["bb_ca"][:1, :1, :]},
        }

        if cf_base_2d is not None:
            # Row-constant fast path: pack all U unique recycle_remaining states into [world*K, 32, cf_pad]
            # (tile-aligned on dim1=32 -> 10x fewer tiles than [world*U*K, 1, cf_pad] and 100% trace-safe!)
            # -> ONE linear_out + ONE transition_c_1 + ONE transition_c_2 (~0.4 ms traced).
            uniq_keys: list[Optional[int]] = []
            cyc_to_u: list[int] = []
            seen_k: dict[Optional[int], int] = {}
            for rem in rem_seq:
                key = None if rem is None else min(int(rem), int(rem_creator.dim) - 1)
                if key not in seen_k:
                    seen_k[key] = len(uniq_keys)
                    uniq_keys.append(key)
                cyc_to_u.append(seen_k[key])
            u_cnt = len(uniq_keys)
            ones_all = torch.cat(
                [(b["padding_mask"] > 0.5).any(dim=-1, keepdim=True).to(torch.float32) for b in rank_bts],
                dim=0,
            ).reshape(world, k_local, 1)  # [world, K, 1]

            def _run_cand_mlp_ops(cf_in_tt, dim0: int, dim1: int, w_cf_raw, w_t1_1_, w_t1_2_, w_t2_1_, w_t2_2_, *, pad_w_cf: bool):
                if pad_w_cf:
                    w_cf_p, own_w_cf_p = _pad_cols_32_dev(w_cf_raw)
                else:
                    w_cf_p, own_w_cf_p = w_cf_raw, False
                c0_u = _exact_f32_mm(cf_in_tt, w_cf_p, transpose_b=True, cfg=cfg)
                if own_w_cf_p:
                    ttnn.deallocate(w_cf_p)
                half_ = int(w_t1_1_.shape[0]) // 2

                def _tr1d(x_in, w1, w2):
                    h = _exact_f32_mm(x_in, w1, transpose_b=True, cfg=cfg)
                    a = ttnn.slice(h, [0, 0, 0], [dim0, dim1, half_])
                    g = ttnn.slice(h, [0, 0, half_], [dim0, dim1, 2 * half_])
                    ttnn.deallocate(h)
                    sig = _accurate_sigmoid(g)
                    sg = ttnn.multiply(g, sig)
                    ttnn.deallocate(sig)
                    ttnn.deallocate(g)
                    sw = ttnn.multiply(sg, a)
                    ttnn.deallocate(sg)
                    ttnn.deallocate(a)
                    out = _exact_f32_mm(sw, w2, transpose_b=True, cfg=cfg)
                    ttnn.deallocate(sw)
                    return out

                c1_u = _tr1d(c0_u, w_t1_1_, w_t1_2_)
                ttnn.deallocate(c0_u)
                c2_u = _tr1d(c1_u, w_t2_1_, w_t2_2_)
                ttnn.deallocate(c1_u)
                if trunk_dtype != ttnn.float32:
                    c2_o = ttnn.typecast(c2_u, trunk_dtype)
                    ttnn.deallocate(c2_u)
                else:
                    c2_o = c2_u
                return c2_o

            can_trace_cc = (
                tracer is not None
                and tracer.enabled
                and getattr(tracer, "_hole_ready", False)
                and getattr(tracer, "_head_scratch", None) is not None
                and dev_masters is not None
                and u_cnt <= _cc_u_max
                and all(k in dev_masters for k in _cc_wkeys)
            )
            c2_out = None
            c2_owned = True
            c2_layout_ku = False
            if can_trace_cc:
                cc_cache = getattr(tracer, "_cand_cond_traces", None)
                if cc_cache is None:
                    cc_cache = {}
                    tracer._cand_cond_traces = cc_cache
                w_refs = tuple(dev_masters[k] for k in _cc_wkeys)
                cc_key = (k_local, cf_pad_dim, str(trunk_dtype), *(id(w) for w in w_refs))
                cc_tr = cc_cache.get(cc_key)
                if cc_tr is None:
                    # Capture one fixed [k_local, 32, cf_pad] trace (~392 KB persistent DRAM across all depths 1..32).
                    owned_cc: list[Any] = []
                    try:
                        cf_zero = torch.zeros((world * k_local, _cc_u_max, cf_pad_dim), dtype=torch.float32)
                        cf_slot = put_sharded(cf_zero, device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                        owned_cc.append(cf_slot)
                        # Eager warmup + output slot allocation (warm ttnn.copy on [k_local, u_max, d_c] too!).
                        c2_warm = _run_cand_mlp_ops(cf_slot, k_local, _cc_u_max, *w_refs, pad_w_cf=True)
                        c2_slot = ttnn.clone(c2_warm)
                        owned_cc.append(c2_slot)
                        ttnn.copy(c2_warm, c2_slot)
                        ttnn.deallocate(c2_warm)
                        ttnn.synchronize_device(device)

                        def _cap_cc():
                            with ag.no_grad():
                                c2_t = _run_cand_mlp_ops(cf_slot, k_local, _cc_u_max, *w_refs, pad_w_cf=True)
                                ttnn.copy(c2_t, c2_slot)
                                ttnn.deallocate(c2_t)

                        tids = tracer._capture_head_runs([_cap_cc])
                        tracer._track(*owned_cc)
                        cc_tr = {"tid": tids[0], "cf_slot": cf_slot, "c2_slot": c2_slot, "u_max": _cc_u_max}
                        cc_cache[cc_key] = cc_tr
                    except Exception as exc:
                        for t in owned_cc:
                            _safe_dealloc(t)
                        cc_tr = "eager"
                        cc_cache[cc_key] = "eager"
                        tracer.refusal_reasons.append(f"cand_cond:{type(exc).__name__}:{exc}")

                if isinstance(cc_tr, dict):
                    u_m = int(cc_tr["u_max"])
                    cf_u_h = torch.zeros((world, k_local, u_m, cf_pad_dim), dtype=torch.float32)
                    cf_b_view = cf_base_2d.reshape(world, k_local, 1, cf_pad_dim)
                    cf_u_h[:, :, :u_cnt, :] = cf_b_view
                    with torch.no_grad():
                        for ui, key in enumerate(uniq_keys):
                            if key is not None and rem_dim > 0:
                                rv = rem_creator({**dummy_b, "recycle_remaining": key}).to(torch.float32).reshape(1, 1, rem_dim)
                                cf_u_h[:, :, ui, rem_col0:rem_col0 + rem_dim] = rv * ones_all
                    cf_u_flat = cf_u_h.reshape(world * k_local, u_m, cf_pad_dim).contiguous()
                    cf_u_tt = put_sharded(cf_u_flat, device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                    ttnn.copy(cf_u_tt, cc_tr["cf_slot"])
                    ttnn.deallocate(cf_u_tt)
                    ttnn.execute_trace(device, cc_tr["tid"], cq_id=0, blocking=False)
                    tracer.stats["cand_cond_replay"] = tracer.stats.get("cand_cond_replay", 0) + 1
                    c2_out = cc_tr["c2_slot"]
                    c2_owned = False
                    c2_layout_ku = True

            if c2_out is None:
                w_cf_tt, own_w_cf = _w_or_put("glue.cond_factory.linear_out.weight", cf.linear_out.weight, pad32=True)
                w_t1_1, own_t1_1 = _w_or_put("glue.transition_c_1.swish_linear.0.weight", t1.swish_linear[0].weight)
                w_t1_2, own_t1_2 = _w_or_put("glue.transition_c_1.linear_out.weight", t1.linear_out.weight)
                w_t2_1, own_t2_1 = _w_or_put("glue.transition_c_2.swish_linear.0.weight", t2.swish_linear[0].weight)
                w_t2_2, own_t2_2 = _w_or_put("glue.transition_c_2.linear_out.weight", t2.linear_out.weight)
                cf_u_h = cf_base_2d.reshape(world, 1, k_local, cf_pad_dim).expand(world, u_cnt, k_local, cf_pad_dim).clone()
                with torch.no_grad():
                    for ui, key in enumerate(uniq_keys):
                        if key is not None and rem_dim > 0:
                            rv = rem_creator({**dummy_b, "recycle_remaining": key}).to(torch.float32).reshape(1, 1, rem_dim)
                            cf_u_h[:, ui, :, rem_col0:rem_col0 + rem_dim] = rv * ones_all
                cf_u_flat = cf_u_h.reshape(world * u_cnt * k_local, 1, cf_pad_dim).contiguous()
                cf_u_tt = put_sharded(cf_u_flat, device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                c2_out = _run_cand_mlp_ops(
                    cf_u_tt, u_cnt * k_local, 1, w_cf_tt, w_t1_1, w_t1_2, w_t2_1, w_t2_2, pad_w_cf=False,
                )
                ttnn.deallocate(cf_u_tt)
                for wt, own in ((w_cf_tt, own_w_cf), (w_t1_1, own_t1_1), (w_t1_2, own_t1_2), (w_t2_1, own_t2_1), (w_t2_2, own_t2_2)):
                    if own:
                        ttnn.deallocate(wt)

            d_c = int(c2_out.shape[-1])
            if mk_tok is not None:
                if mk_tok.dtype == trunk_dtype:
                    bcast_m = mk_tok
                    own_bm = False
                else:
                    bcast_m = ttnn.typecast(mk_tok, trunk_dtype)
                    own_bm = True
            else:
                ones_h = torch.ones((1, n_tok, 1), dtype=torch.float32)
                bcast_m = ttnn.from_torch(
                    ones_h, dtype=trunk_dtype, layout=ttnn.TILE_LAYOUT,
                    device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                own_bm = True

            u_devs = []
            if c2_layout_ku:
                c2_rm = ttnn.to_layout(c2_out, ttnn.ROW_MAJOR_LAYOUT)
                for ui in range(u_cnt):
                    cu_rm = ttnn.slice(c2_rm, [0, ui, 0], [k_local, ui + 1, d_c])
                    cu_1 = ttnn.to_layout(cu_rm, ttnn.TILE_LAYOUT)
                    ttnn.deallocate(cu_rm)
                    cu_full = ttnn.multiply(bcast_m, cu_1)
                    ttnn.deallocate(cu_1)
                    u_devs.append(cu_full)
                ttnn.deallocate(c2_rm)
            else:
                for ui in range(u_cnt):
                    if u_cnt == 1 and c2_owned:
                        cu_1 = c2_out
                    else:
                        cu_1 = ttnn.slice(c2_out, [ui * k_local, 0, 0], [(ui + 1) * k_local, 1, d_c])
                    cu_full = ttnn.multiply(bcast_m, cu_1)
                    if cu_1 is not c2_out:
                        ttnn.deallocate(cu_1)
                    u_devs.append(cu_full)
            if c2_owned:
                ttnn.deallocate(c2_out)
            if own_bm:
                ttnn.deallocate(bcast_m)

            # Build per-cycle list, cloning any repeated unique rem so caller owns distinct buffers.
            used_u: set[int] = set()
            ck_tt = []
            for ui in cyc_to_u:
                if ui not in used_u:
                    used_u.add(ui)
                    ck_tt.append(u_devs[ui])
                else:
                    ck_tt.append(ttnn.clone(u_devs[ui]))
            if m_f32_owned and m_f32 is not None:
                ttnn.deallocate(m_f32)
            return s0_tt, ck_tt
        else:
            w_cf_tt, own_w_cf = _w_or_put("glue.cond_factory.linear_out.weight", cf.linear_out.weight, pad32=True)
            w_t1_1, own_t1_1 = _w_or_put("glue.transition_c_1.swish_linear.0.weight", t1.swish_linear[0].weight)
            w_t1_2, own_t1_2 = _w_or_put("glue.transition_c_1.linear_out.weight", t1.linear_out.weight)
            w_t2_1, own_t2_1 = _w_or_put("glue.transition_c_2.swish_linear.0.weight", t2.swish_linear[0].weight)
            w_t2_2, own_t2_2 = _w_or_put("glue.transition_c_2.linear_out.weight", t2.linear_out.weight)
            half = int(w_t1_1.shape[0]) // 2
            if int(cf_base_h.shape[-1]) < cf_pad_dim:
                cf_base_pad = torch.nn.functional.pad(cf_base_h, (0, cf_pad_dim - int(cf_base_h.shape[-1])))
            else:
                cf_base_pad = cf_base_h
            cf_tt = put_sharded(cf_base_pad, device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            c_base = _exact_f32_mm(cf_tt, w_cf_tt, transpose_b=True, cfg=cfg)
            ttnn.deallocate(cf_tt)

            def _transition(x_in, w1, w2):
                h = _exact_f32_mm(x_in, w1, transpose_b=True, cfg=cfg)
                a = ttnn.slice(h, [0, 0, 0], [k_local, n_tok, half])
                g = ttnn.slice(h, [0, 0, half], [k_local, n_tok, 2 * half])
                ttnn.deallocate(h)
                sig = _accurate_sigmoid(g)
                sg = ttnn.multiply(g, sig)
                ttnn.deallocate(sig)
                ttnn.deallocate(g)
                sw = ttnn.multiply(sg, a)
                ttnn.deallocate(sg)
                ttnn.deallocate(a)
                out = _exact_f32_mm(sw, w2, transpose_b=True, cfg=cfg)
                ttnn.deallocate(sw)
                if m_f32 is not None:
                    om = ttnn.multiply(out, m_f32)
                    ttnn.deallocate(out)
                    out = om
                return out

            cache_by_rem: dict[Optional[int], Any] = {}
            ck_tt = []
            for rem in rem_seq:
                key = None if rem is None else min(int(rem), int(rem_creator.dim) - 1)
                if key in cache_by_rem:
                    ck_tt.append(ttnn.clone(cache_by_rem[key]))
                    continue
                if key is None:
                    c_in = ttnn.multiply(c_base, m_f32) if m_f32 is not None else ttnn.clone(c_base)
                else:
                    with torch.no_grad():
                        rv = rem_creator({**dummy_b, "recycle_remaining": key}).to(torch.float32).reshape(rem_dim)
                        e_rem = torch.zeros((1, 1, cf_pad_dim), dtype=torch.float32)
                        e_rem[0, 0, rem_col0:rem_col0 + rem_dim] = rv
                    e_rem_tt = _put_replicated_f32(e_rem, device)
                    bias_tt = _exact_f32_mm(e_rem_tt, w_cf_tt, transpose_b=True, cfg=cfg)
                    ttnn.deallocate(e_rem_tt)
                    c_sum = ttnn.add(c_base, bias_tt)
                    ttnn.deallocate(bias_tt)
                    if m_f32 is not None:
                        c_in = ttnn.multiply(c_sum, m_f32)
                        ttnn.deallocate(c_sum)
                    else:
                        c_in = c_sum
                c1 = _transition(c_in, w_t1_1, w_t1_2)
                ttnn.deallocate(c_in)
                c2 = _transition(c1, w_t2_1, w_t2_2)
                ttnn.deallocate(c1)
                if trunk_dtype != ttnn.float32:
                    c_out = ttnn.typecast(c2, trunk_dtype)
                    ttnn.deallocate(c2)
                else:
                    c_out = c2
                cache_by_rem[key] = c_out
                ck_tt.append(c_out)

            ttnn.deallocate(c_base)

        for wt, owned in (
            (w_cf_tt, own_w_cf),
            (w_t1_1, own_t1_1), (w_t1_2, own_t1_2),
            (w_t2_1, own_t2_1), (w_t2_2, own_t2_2),
        ):
            if owned:
                ttnn.deallocate(wt)
        if m_f32_owned and m_f32 is not None:
            ttnn.deallocate(m_f32)

    return s0_tt, ck_tt


class DeviceWinnerGlue:
    """Device-resident forward + analytical fp32 backward for the 6 winner host-glue projections.

    Replaces the 32-rank CPU ``init_repr.linear_out``, ``cond_factory.linear_out``,
    ``transition_c_1``, and ``transition_c_2`` forward + ``torch.autograd.backward`` (~285 ms/step
    + 33 MB D2H) with exact fp32 HiFi4 device ops across all 32 chips in parallel (~8 ms + 5.7 MB
    D2H for only the 5 tiny CPU embeddings).
    """

    _W_KEYS = (
        "glue.init_repr_factory.linear_out.weight",
        "glue.cond_factory.linear_out.weight",
        "glue.transition_c_1.swish_linear.0.weight",
        "glue.transition_c_1.linear_out.weight",
        "glue.transition_c_2.swish_linear.0.weight",
        "glue.transition_c_2.linear_out.weight",
    )

    def __init__(self, glue, factory_split: FactoryStaticSplit, device, *, tracer: Optional["SPMDMeshTracer"] = None):
        self.glue = glue
        self.split = factory_split
        self.device = device
        self.tracer = tracer
        self._p_ir_dyn = None
        self._p_cf_dyn = None
        self._ir_pad_in = 0
        self._cf_pad_in = 0
        self._ir_orig_in = int(glue.init_repr_factory.linear_out.weight.shape[1])
        self._cf_orig_in = int(glue.cond_factory.linear_out.weight.shape[1])
        self._traces: dict[tuple, Any] = {}

    def _trace_key(
        self, n_tok: int, m1_tok, trunk_dtype, dev_masters: Mapping[str, Any], b_local: int = 1,
        cf_is_2d: bool = False,
    ) -> tuple:
        def _addr(t):
            return t.buffer_address() if hasattr(t, "buffer_address") else id(t)

        return (
            int(b_local),
            int(n_tok),
            bool(cf_is_2d),
            m1_tok is not None,
            None if m1_tok is None else str(m1_tok.dtype),
            str(trunk_dtype),
            tuple(_addr(dev_masters[k]) for k in self._W_KEYS),
        )

    def _ensure_gather_mats(self, sample_batch: Mapping[str, Any]) -> None:
        if self._p_ir_dyn is not None:
            return
        self.split.ensure_probed(sample_batch)
        self._ir_pad_in = ((self._ir_orig_in + 31) // 32) * 32
        self._cf_pad_in = ((self._cf_orig_in + 31) // 32) * 32
        self._p_ir_dyn = _put_replicated_f32(self.split.ir.gather_matrix(self._ir_pad_in), self.device)
        self._p_cf_dyn = _put_replicated_f32(self.split.cf.gather_matrix(self._cf_pad_in), self.device)

    def _fwd_device_ops(
        self,
        ir_tt,
        cf_tt,
        m1_tok,
        n_tok: int,
        trunk_dtype,
        dev_masters: Mapping[str, Any],
    ):
        """Pure device-op forward body shared identically by eager and MeshTrace capture."""
        import ttnn
        from .. import autograd as ag

        cfg = ag.precise_config()
        m_f32 = None
        m_f32_owned = False
        if m1_tok is not None:
            if m1_tok.dtype == ttnn.float32:
                m_f32 = m1_tok
            else:
                m_f32 = ttnn.typecast(m1_tok, ttnn.float32)
                m_f32_owned = True

        w_ir_pad, own_w_ir = _pad_cols_32_dev(dev_masters[self._W_KEYS[0]])
        w_cf_pad, own_w_cf = _pad_cols_32_dev(dev_masters[self._W_KEYS[1]])

        s_i_raw = _exact_f32_mm(ir_tt, w_ir_pad, transpose_b=True, cfg=cfg)
        if m_f32 is not None:
            s_i_dev = ttnn.multiply(s_i_raw, m_f32)
            ttnn.deallocate(s_i_raw)
        else:
            s_i_dev = s_i_raw

        # When cf_tt is row-constant [b_loc, 1, cf_pad] (100% of real steps), run linear_out +
        # transition_c_1 + transition_c_2 on [b_loc, 1, D] (8x fewer tiles, 256x fewer rows,
        # 8x smaller saved activations) and broadcast+mask ONLY the final output by m_f32
        # (mathematically exact since all 5 linears have bias=None and SwiGLU(0) = 0).
        cf_row_const = (int(cf_tt.shape[1]) == 1 and n_tok > 1 and m_f32 is not None)
        if cf_row_const:
            c0_dev = _exact_f32_mm(cf_tt, w_cf_pad, transpose_b=True, cfg=cfg)
        else:
            c0_raw = _exact_f32_mm(cf_tt, w_cf_pad, transpose_b=True, cfg=cfg)
            if m_f32 is not None:
                c0_dev = ttnn.multiply(c0_raw, m_f32)
                ttnn.deallocate(c0_raw)
            else:
                c0_dev = c0_raw

        w_t1_1 = dev_masters[self._W_KEYS[2]]
        w_t1_2 = dev_masters[self._W_KEYS[3]]
        w_t2_1 = dev_masters[self._W_KEYS[4]]
        w_t2_2 = dev_masters[self._W_KEYS[5]]
        half = int(w_t1_1.shape[0]) // 2
        b_loc = int(c0_dev.shape[0])
        c_seq = 1 if cf_row_const else n_tok

        def _tr_fwd_save(x_in, w1, w2, *, apply_mask: bool):
            h = _exact_f32_mm(x_in, w1, transpose_b=True, cfg=cfg)
            a = ttnn.slice(h, [0, 0, 0], [b_loc, c_seq, half])
            g = ttnn.slice(h, [0, 0, half], [b_loc, c_seq, 2 * half])
            ttnn.deallocate(h)
            sig = _accurate_sigmoid(g)
            sg = ttnn.multiply(g, sig)
            ttnn.deallocate(g)
            sw = ttnn.multiply(sg, a)
            out = _exact_f32_mm(sw, w2, transpose_b=True, cfg=cfg)
            if apply_mask and m_f32 is not None:
                om = ttnn.multiply(out, m_f32)
                ttnn.deallocate(out)
                out = om
            return out, (a, sig, sg, sw)

        c1_dev, st1 = _tr_fwd_save(c0_dev, w_t1_1, w_t1_2, apply_mask=(not cf_row_const))
        c2_raw, st2 = _tr_fwd_save(c1_dev, w_t2_1, w_t2_2, apply_mask=(not cf_row_const))
        if cf_row_const:
            c2_f32 = ttnn.multiply(c2_raw, m_f32)
            ttnn.deallocate(c2_raw)
        else:
            c2_f32 = c2_raw
        if trunk_dtype != ttnn.float32:
            c_out_dev = ttnn.typecast(c2_f32, trunk_dtype)
            ttnn.deallocate(c2_f32)
        else:
            c_out_dev = c2_f32

        return (
            s_i_dev, c_out_dev, c0_dev, c1_dev, st1, st2,
            w_ir_pad, own_w_ir, w_cf_pad, own_w_cf, m_f32, m_f32_owned,
        )

    def _bwd_device_ops(
        self,
        ds_i,
        dc_out,
        *,
        ir_tt,
        cf_tt,
        w_ir_pad,
        w_cf_pad,
        c0_dev,
        c1_dev,
        st1,
        st2,
        m_f32,
        dev_masters: Mapping[str, Any],
        consume_saved: bool,
    ):
        """Pure device-op backward body shared identically by eager and MeshTrace capture."""
        import ttnn
        from .. import autograd as ag

        cfg = ag.precise_config()
        w_t1_1 = dev_masters[self._W_KEYS[2]]
        w_t1_2 = dev_masters[self._W_KEYS[3]]
        w_t2_1 = dev_masters[self._W_KEYS[4]]
        w_t2_2 = dev_masters[self._W_KEYS[5]]

        def _mm2d_t_a(a_3d, b_3d):
            bn = int(a_3d.shape[0]) * int(a_3d.shape[1])
            a2 = ttnn.reshape(a_3d, [bn, int(a_3d.shape[2])])
            b2 = ttnn.reshape(b_3d, [bn, int(b_3d.shape[2])])
            out = _exact_f32_mm(a2, b2, transpose_a=True, cfg=cfg)
            _safe_dealloc(a2, keep=a_3d)
            _safe_dealloc(b2, keep=b_3d)
            return out

        cf_row_const = (int(cf_tt.shape[1]) == 1 and int(dc_out.shape[1]) > 1 and m_f32 is not None)

        def _tr_bwd(d_out, x_in, st, w1, w2, *, apply_mask: bool):
            a, sig, sg, sw = st
            d_out_f32 = d_out if d_out.dtype == ttnn.float32 else ttnn.typecast(d_out, ttnn.float32)
            own_df = d_out_f32 is not d_out
            if apply_mask and m_f32 is not None:
                d_out_m = ttnn.multiply(d_out_f32, m_f32)
                if own_df:
                    ttnn.deallocate(d_out_f32)
            else:
                d_out_m = d_out_f32 if own_df else ttnn.clone(d_out_f32)

            dw2 = _mm2d_t_a(d_out_m, sw)
            d_sw = _exact_f32_mm(d_out_m, w2, cfg=cfg)
            ttnn.deallocate(d_out_m)

            d_a = ttnn.multiply(d_sw, sg)
            d_sg = ttnn.multiply(d_sw, a)
            ttnn.deallocate(d_sw)

            one_m_sig = ttnn.rsub(sig, 1.0)
            sg_term = ttnn.multiply(sg, one_m_sig)
            ttnn.deallocate(one_m_sig)
            dsilu = ttnn.add(sig, sg_term)
            ttnn.deallocate(sg_term)
            d_g = ttnn.multiply(d_sg, dsilu)
            ttnn.deallocate(d_sg)
            ttnn.deallocate(dsilu)

            d_h = ttnn.concat([d_a, d_g], dim=-1)
            ttnn.deallocate(d_a)
            ttnn.deallocate(d_g)

            dw1 = _mm2d_t_a(d_h, x_in)
            d_x = _exact_f32_mm(d_h, w1, cfg=cfg)
            ttnn.deallocate(d_h)
            if consume_saved:
                for t in (a, sig, sg, sw):
                    ttnn.deallocate(t)
            return d_x, dw1, dw2

        if cf_row_const:
            dc_f32 = dc_out if dc_out.dtype == ttnn.float32 else ttnn.typecast(dc_out, ttnn.float32)
            own_dc = dc_f32 is not dc_out
            dc_m = ttnn.multiply(dc_f32, m_f32)
            if own_dc:
                ttnn.deallocate(dc_f32)
            dc_red = ttnn.sum(dc_m, dim=1, keepdim=True, compute_kernel_config=cfg)
            ttnn.deallocate(dc_m)
            d_c1, dw_t2_1, dw_t2_2 = _tr_bwd(dc_red, c1_dev, st2, w_t2_1, w_t2_2, apply_mask=False)
            ttnn.deallocate(dc_red)
            if consume_saved:
                ttnn.deallocate(c1_dev)
            d_c0, dw_t1_1, dw_t1_2 = _tr_bwd(d_c1, c0_dev, st1, w_t1_1, w_t1_2, apply_mask=False)
            ttnn.deallocate(d_c1)
            if consume_saved:
                ttnn.deallocate(c0_dev)
            d_c0_m = d_c0
            dw_cf_pad = _mm2d_t_a(d_c0_m, cf_tt)
            if consume_saved:
                ttnn.deallocate(cf_tt)
        else:
            d_c1, dw_t2_1, dw_t2_2 = _tr_bwd(dc_out, c1_dev, st2, w_t2_1, w_t2_2, apply_mask=True)
            if consume_saved:
                ttnn.deallocate(c1_dev)
            d_c0, dw_t1_1, dw_t1_2 = _tr_bwd(d_c1, c0_dev, st1, w_t1_1, w_t1_2, apply_mask=True)
            ttnn.deallocate(d_c1)
            if consume_saved:
                ttnn.deallocate(c0_dev)

            if m_f32 is not None:
                d_c0_m = ttnn.multiply(d_c0, m_f32)
                ttnn.deallocate(d_c0)
            else:
                d_c0_m = d_c0
            dw_cf_pad = _mm2d_t_a(d_c0_m, cf_tt)
            if consume_saved:
                ttnn.deallocate(cf_tt)
        dw_cf = _unpad_cols_dev(dw_cf_pad, self._cf_orig_in)
        if dw_cf is not dw_cf_pad:
            ttnn.deallocate(dw_cf_pad)

        w_cf_dyn = _exact_f32_mm(w_cf_pad, self._p_cf_dyn, cfg=cfg)
        d_cf_dyn_dev = _exact_f32_mm(d_c0_m, w_cf_dyn, cfg=cfg)
        ttnn.deallocate(w_cf_dyn)
        ttnn.deallocate(d_c0_m)

        ds_f32 = ds_i if ds_i.dtype == ttnn.float32 else ttnn.typecast(ds_i, ttnn.float32)
        own_dsf = ds_f32 is not ds_i
        if m_f32 is not None:
            d_s_m = ttnn.multiply(ds_f32, m_f32)
            if own_dsf:
                ttnn.deallocate(ds_f32)
        else:
            d_s_m = ds_f32 if own_dsf else ttnn.clone(ds_f32)
        dw_ir_pad = _mm2d_t_a(d_s_m, ir_tt)
        if consume_saved:
            ttnn.deallocate(ir_tt)
        dw_ir = _unpad_cols_dev(dw_ir_pad, self._ir_orig_in)
        if dw_ir is not dw_ir_pad:
            ttnn.deallocate(dw_ir_pad)

        w_ir_dyn = _exact_f32_mm(w_ir_pad, self._p_ir_dyn, cfg=cfg)
        d_ir_dyn_dev = _exact_f32_mm(d_s_m, w_ir_dyn, cfg=cfg)
        ttnn.deallocate(w_ir_dyn)
        ttnn.deallocate(d_s_m)

        return (dw_ir, dw_cf, dw_t1_1, dw_t1_2, dw_t2_1, dw_t2_2), d_ir_dyn_dev, d_cf_dyn_dev

    def _capture_pair(
        self,
        key: tuple,
        *,
        ir_src,
        cf_src,
        m1_src,
        ds_src,
        dc_src,
        n_tok: int,
        trunk_dtype,
        dev_masters: Mapping[str, Any],
    ) -> bool:
        """Capture paired (fwd, bwd) traces with persistent outside-hole saved activation slots."""
        import ttnn
        from .. import autograd as ag

        tracer = self.tracer
        if tracer is None or not tracer.enabled or not tracer._hole_ready:
            return False

        owned_local: list[Any] = []

        def _mk(t):
            c = ttnn.clone(t)
            ttnn.copy(t, c)
            owned_local.append(c)
            return c

        try:
            with ag.no_grad():
                ir_slot = _mk(ir_src)
                cf_slot = _mk(cf_src)
                m_slot = _mk(m1_src) if m1_src is not None else None
                ds_slot = _mk(ds_src)
                dc_slot = _mk(dc_src)

                # Eager warmup: allocates persistent activation & output slots + warms all kernels/copies.
                (
                    s_w, c_w, c0_w, c1_w, st1_w, st2_w,
                    wir_w, own_wir, wcf_w, own_wcf, mf_w, own_mf,
                ) = self._fwd_device_ops(ir_slot, cf_slot, m_slot, n_tok, trunk_dtype, dev_masters)

                s_i_out = _mk(s_w)
                c_out = _mk(c_w)
                c0_slot = _mk(c0_w)
                c1_slot = _mk(c1_w)
                st1_slots = tuple(_mk(t) for t in st1_w)
                st2_slots = tuple(_mk(t) for t in st2_w)
                wir_slot = _mk(wir_w) if own_wir else None
                wcf_slot = _mk(wcf_w) if own_wcf else None
                mf_slot = _mk(mf_w) if own_mf else None
                for t in (s_w, c_w, c0_w, c1_w, *st1_w, *st2_w):
                    ttnn.deallocate(t)
                if own_wir:
                    ttnn.deallocate(wir_w)
                if own_wcf:
                    ttnn.deallocate(wcf_w)
                if own_mf:
                    ttnn.deallocate(mf_w)

                dws_w, dir_w, dcf_w = self._bwd_device_ops(
                    ds_slot, dc_slot,
                    ir_tt=ir_slot, cf_tt=cf_slot,
                    w_ir_pad=(wir_slot if wir_slot is not None else dev_masters[self._W_KEYS[0]]),
                    w_cf_pad=(wcf_slot if wcf_slot is not None else dev_masters[self._W_KEYS[1]]),
                    c0_dev=c0_slot, c1_dev=c1_slot, st1=st1_slots, st2=st2_slots,
                    m_f32=(mf_slot if mf_slot is not None else m_slot),
                    dev_masters=dev_masters,
                    consume_saved=False,
                )
                dw_out = {k: _mk(g) for k, g in zip(self._W_KEYS, dws_w)}
                d_ir_dyn_out = _mk(dir_w)
                d_cf_dyn_out = _mk(dcf_w)
                for t in (*dws_w, dir_w, dcf_w):
                    ttnn.deallocate(t)
                ttnn.synchronize_device(self.device)

            def _cap_fwd():
                with ag.no_grad():
                    (
                        s_t, c_t, c0_t, c1_t, st1_t, st2_t,
                        wir_t, own_wi, wcf_t, own_wc, mf_t, own_m,
                    ) = self._fwd_device_ops(ir_slot, cf_slot, m_slot, n_tok, trunk_dtype, dev_masters)
                    ttnn.copy(s_t, s_i_out)
                    ttnn.copy(c_t, c_out)
                    ttnn.copy(c0_t, c0_slot)
                    ttnn.copy(c1_t, c1_slot)
                    for src, dst in zip(st1_t, st1_slots):
                        ttnn.copy(src, dst)
                    for src, dst in zip(st2_t, st2_slots):
                        ttnn.copy(src, dst)
                    if own_wi and wir_slot is not None:
                        ttnn.copy(wir_t, wir_slot)
                        ttnn.deallocate(wir_t)
                    if own_wc and wcf_slot is not None:
                        ttnn.copy(wcf_t, wcf_slot)
                        ttnn.deallocate(wcf_t)
                    if own_m and mf_slot is not None:
                        ttnn.copy(mf_t, mf_slot)
                        ttnn.deallocate(mf_t)
                    for t in (s_t, c_t, c0_t, c1_t, *st1_t, *st2_t):
                        ttnn.deallocate(t)

            def _cap_bwd():
                with ag.no_grad():
                    dws_t, dir_t, dcf_t = self._bwd_device_ops(
                        ds_slot, dc_slot,
                        ir_tt=ir_slot, cf_tt=cf_slot,
                        w_ir_pad=(wir_slot if wir_slot is not None else dev_masters[self._W_KEYS[0]]),
                        w_cf_pad=(wcf_slot if wcf_slot is not None else dev_masters[self._W_KEYS[1]]),
                        c0_dev=c0_slot, c1_dev=c1_slot, st1=st1_slots, st2=st2_slots,
                        m_f32=(mf_slot if mf_slot is not None else m_slot),
                        dev_masters=dev_masters,
                        consume_saved=False,
                    )
                    for k, src in zip(self._W_KEYS, dws_t):
                        ttnn.copy(src, dw_out[k])
                        ttnn.deallocate(src)
                    ttnn.copy(dir_t, d_ir_dyn_out)
                    ttnn.deallocate(dir_t)
                    ttnn.copy(dcf_t, d_cf_dyn_out)
                    ttnn.deallocate(dcf_t)

            tids = tracer._capture_runs([_cap_fwd, _cap_bwd])
            tracer._track(*owned_local)
            self._traces[key] = {
                "tid_fwd": tids[0],
                "tid_bwd": tids[1],
                "ir_slot": ir_slot,
                "cf_slot": cf_slot,
                "m_slot": m_slot,
                "s_i_out": s_i_out,
                "c_out": c_out,
                "ds_slot": ds_slot,
                "dc_slot": dc_slot,
                "ds_dtype": str(ds_src.dtype),
                "dc_dtype": str(dc_src.dtype),
                "dw_out": dw_out,
                "d_ir_dyn_out": d_ir_dyn_out,
                "d_cf_dyn_out": d_cf_dyn_out,
            }
            return True
        except Exception as exc:
            for t in owned_local:
                _safe_dealloc(t)
            self._traces[key] = "eager"
            tracer.stats["refused"] += 1
            tracer.refusal_reasons.append(f"win_glue:{type(exc).__name__}:{exc}")
            return False

    def forward(
        self,
        stacked_bw: Mapping[str, Any],
        win_indices: Optional[Sequence[int]],
        k_local: int,
        *,
        prefetched: Optional[PrefetchedStep],
        m1_tok,
        recycle_remaining: Optional[int],
        trunk_dtype,
        dev_masters: Mapping[str, Any],
    ) -> Tuple[Any, Any, dict]:
        """Run winner ``init_repr`` and ``conditioning`` on device and save compact activations."""
        import ttnn
        from .. import autograd as ag
        from .mesh_dp import put_sharded

        self._ensure_gather_mats(stacked_bw)
        mask = stacked_bw["padding_mask"]
        n_ex = int(mask.shape[0])
        n_tok = int(mask.shape[1])

        # Live trainable embeddings ONLY (5 tiny nn.Embeddings with autograd enabled, ~2 ms total!).
        ir_parts, ir_dyn_cat = self.split.ir.eval_dynamic(stacked_bw, grad=True)
        cf_parts, cf_dyn_cat = self.split.cf.eval_dynamic(stacked_bw, grad=True)

        cf_row_2d = None
        if prefetched is not None:
            is_k1_id = (win_indices is None) or (k_local == 1 and all(int(w) == 0 for w in win_indices))
            if is_k1_id:
                ir_pad = prefetched.ir_static
                if prefetched.cf_static is not None:
                    cf_buf = prefetched.cf_static
                else:
                    cf_row_2d = prefetched.cf_static_2d
                    cf_buf = None
            else:
                flat_idx = torch.tensor([r * k_local + int(w) for r, w in enumerate(win_indices)], dtype=torch.long)
                ir_pad = prefetched.ir_static.index_select(0, flat_idx)
                if prefetched.cf_static is not None:
                    cf_buf = prefetched.cf_static.index_select(0, flat_idx)
                else:
                    cf_row_2d = prefetched.cf_static_2d.index_select(0, flat_idx)
                    cf_buf = None
            if int(ir_pad.shape[-1]) < self._ir_pad_in:
                ir_pad = torch.nn.functional.pad(ir_pad, (0, self._ir_pad_in - int(ir_pad.shape[-1])))
        else:
            ir_pad = self.split.ir.build_static_template(stacked_bw, pad_to=self._ir_pad_in)
            cf_buf = self.split.cf.build_static_template(stacked_bw, pad_to=self._cf_pad_in)

        cf_is_2d = False
        with torch.no_grad():
            for feat, c0, c1 in ir_parts:
                ir_pad[:, :, c0:c1] = feat.detach()

            rem_col0 = self.split.cf.rem_col0
            rem_dim = self.split.cf.rem_dim
            if cf_row_2d is not None and m1_tok is not None:
                # Fast path: keep cf 2D [n_ex, cf_pad] on CPU (~328 KB vs 84 MB) and broadcast+mask
                # on device inside the traced forward pass (~0.08 ms vs ~75 ms CPU expand).
                cf_2d = cf_row_2d.clone()
                if int(cf_2d.shape[-1]) < self._cf_pad_in:
                    cf_2d = torch.nn.functional.pad(cf_2d, (0, self._cf_pad_in - int(cf_2d.shape[-1])))
                m_bool = mask > 0.5
                ones_m = m_bool.any(dim=-1, keepdim=True).to(torch.float32)
                dyn_row_const = True
                if cf_parts:
                    first_idx = m_bool.to(torch.int64).argmax(dim=-1)
                    ex_idx = torch.arange(n_ex, device=mask.device)
                    for feat, c0, c1 in cf_parts:
                        fd = feat.detach()
                        f0 = fd[ex_idx, first_idx]
                        if not bool(((fd == f0.unsqueeze(1)) | (~m_bool.unsqueeze(-1))).all()):
                            dyn_row_const = False
                            break
                        cf_2d[:, c0:c1] = f0 * ones_m
                if dyn_row_const and rem_dim > 0:
                    if recycle_remaining is not None:
                        rem_creator = self.split.cf.rem_creator
                        rv = rem_creator({**stacked_bw, "recycle_remaining": recycle_remaining}).to(torch.float32)
                        if rv.ndim == 2:
                            cf_2d[:, rem_col0:rem_col0 + rem_dim] = rv * ones_m
                        elif rv.ndim == 3 and int(rv.shape[1]) == 1:
                            cf_2d[:, rem_col0:rem_col0 + rem_dim] = rv[:, 0, :] * ones_m
                        else:
                            first_idx = m_bool.to(torch.int64).argmax(dim=-1)
                            ex_idx = torch.arange(n_ex, device=mask.device)
                            rv3 = _fc_expand(rv, n_tok)
                            r0 = rv3[ex_idx, first_idx]
                            if bool(((rv3 == r0.unsqueeze(1)) | (~m_bool.unsqueeze(-1))).all()):
                                cf_2d[:, rem_col0:rem_col0 + rem_dim] = r0 * ones_m
                            else:
                                dyn_row_const = False
                    else:
                        cf_2d[:, rem_col0:rem_col0 + rem_dim] = 0.0
                if dyn_row_const:
                    cf_buf = cf_2d.unsqueeze(1)
                    cf_is_2d = True

            if not cf_is_2d:
                if cf_buf is None:
                    cf_buf = cf_row_2d.unsqueeze(1).expand(n_ex, n_tok, int(cf_row_2d.shape[-1])).clone()
                    cf_buf[:, :, :self.split.cf.total_dim] = self.glue.cond_factory.apply_padding_mask(
                        cf_buf[:, :, :self.split.cf.total_dim], mask,
                    )
                if int(cf_buf.shape[-1]) < self._cf_pad_in:
                    cf_buf = torch.nn.functional.pad(cf_buf, (0, self._cf_pad_in - int(cf_buf.shape[-1])))
                for feat, c0, c1 in cf_parts:
                    cf_buf[:, :, c0:c1] = feat.detach()
                if rem_dim > 0:
                    if recycle_remaining is not None:
                        rem_creator = self.split.cf.rem_creator
                        rv = rem_creator({**stacked_bw, "recycle_remaining": recycle_remaining}).to(torch.float32)
                        rv = _fc_expand(rv, n_tok)
                        rv = self.glue.cond_factory.apply_padding_mask(rv, mask)
                        cf_buf[:, :, rem_col0:rem_col0 + rem_dim] = rv
                    else:
                        cf_buf[:, :, rem_col0:rem_col0 + rem_dim] = 0.0

        with ag.no_grad():
            ir_tt = put_sharded(ir_pad, self.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            cf_tt = put_sharded(cf_buf, self.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            b_local = int(ir_tt.shape[0])

            tkey = (
                self._trace_key(n_tok, m1_tok, trunk_dtype, dev_masters, b_local=b_local, cf_is_2d=cf_is_2d)
                if (self.tracer is not None and self.tracer.enabled) else None
            )
            tr = self._traces.get(tkey) if tkey is not None else None
            if isinstance(tr, dict):
                ttnn.copy(ir_tt, tr["ir_slot"])
                ttnn.copy(cf_tt, tr["cf_slot"])
                ttnn.deallocate(ir_tt)
                ttnn.deallocate(cf_tt)
                if tr["m_slot"] is not None:
                    ttnn.copy(m1_tok, tr["m_slot"])
                ttnn.execute_trace(self.device, tr["tid_fwd"], cq_id=0, blocking=False)
                self.tracer.stats["win_glue_replay"] += 1
                s_i_dev = ttnn.clone(tr["s_i_out"])
                c_out_dev = ttnn.clone(tr["c_out"])
                saved = {
                    "traced": tr,
                    "ir_dyn_cat": ir_dyn_cat,
                    "cf_dyn_cat": cf_dyn_cat,
                    "cf_is_2d": cf_is_2d,
                    "cf_mask": mask if cf_is_2d else None,
                    "world": n_ex,
                    "n_tok": n_tok,
                }
                return s_i_dev, c_out_dev, saved

            want_cap = (
                tkey is not None
                and tr is None
                and self.tracer._hole_ready
            )
            cap_ir = ttnn.clone(ir_tt) if want_cap else None
            cap_cf = ttnn.clone(cf_tt) if want_cap else None
            cap_m1 = (ttnn.clone(m1_tok) if (want_cap and m1_tok is not None) else None)

            (
                s_i_dev, c_out_dev, c0_dev, c1_dev, st1, st2,
                w_ir_pad, own_w_ir, w_cf_pad, own_w_cf, m_f32, m_f32_owned,
            ) = self._fwd_device_ops(ir_tt, cf_tt, m1_tok, n_tok, trunk_dtype, dev_masters)

        saved = {
            "ir_tt": ir_tt,
            "cf_tt": cf_tt,
            "w_ir_pad": w_ir_pad,
            "own_w_ir": own_w_ir,
            "w_cf_pad": w_cf_pad,
            "own_w_cf": own_w_cf,
            "c0_dev": c0_dev,
            "c1_dev": c1_dev,
            "st1": st1,
            "st2": st2,
            "m_f32": m_f32,
            "m_f32_owned": m_f32_owned,
            "ir_dyn_cat": ir_dyn_cat,
            "cf_dyn_cat": cf_dyn_cat,
            "cf_is_2d": cf_is_2d,
            "cf_mask": mask if cf_is_2d else None,
            "world": n_ex,
            "n_tok": n_tok,
        }
        if want_cap:
            saved["_cap"] = (tkey, cap_ir, cap_cf, cap_m1, trunk_dtype)
        return s_i_dev, c_out_dev, saved

    def backward(
        self,
        ds_i,
        dc_out,
        saved: dict,
        dev_masters: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Compute exact per-chip device grads for all 6 weights + backprop the 5 CPU embeddings."""
        import ttnn
        from .. import autograd as ag
        from .mesh_dp import read_sharded

        n_tok = saved["n_tok"]
        world = saved["world"]
        cf_is_2d = bool(saved.get("cf_is_2d", False))
        cf_n_seq = 1 if cf_is_2d else n_tok

        n_ir_dyn = len(self.split.ir.dynamic_cols)
        n_cf_dyn = len(self.split.cf.dynamic_cols)
        want_ir_dyn = bool(n_ir_dyn > 0 and saved["ir_dyn_cat"].requires_grad)
        want_cf_dyn = bool(n_cf_dyn > 0 and saved["cf_dyn_cat"].requires_grad)

        if "traced" in saved:
            tr = saved["traced"]
            with ag.no_grad():
                ttnn.copy(ds_i, tr["ds_slot"])
                ttnn.copy(dc_out, tr["dc_slot"])
                ttnn.execute_trace(self.device, tr["tid_bwd"], cq_id=0, blocking=False)
                d_ir_pad_h = (
                    read_sharded(tr["d_ir_dyn_out"], self.device).float().reshape(world, n_tok, -1)
                    if want_ir_dyn else None
                )
                d_cf_pad_h = (
                    read_sharded(tr["d_cf_dyn_out"], self.device).float().reshape(world, cf_n_seq, -1)
                    if want_cf_dyn else None
                )
                out_grads = {k: ttnn.clone(tr["dw_out"][k]) for k in self._W_KEYS}
        else:
            with ag.no_grad():
                dws, d_ir_dyn_dev, d_cf_dyn_dev = self._bwd_device_ops(
                    ds_i, dc_out,
                    ir_tt=saved["ir_tt"],
                    cf_tt=saved["cf_tt"],
                    w_ir_pad=saved["w_ir_pad"],
                    w_cf_pad=saved["w_cf_pad"],
                    c0_dev=saved["c0_dev"],
                    c1_dev=saved["c1_dev"],
                    st1=saved["st1"],
                    st2=saved["st2"],
                    m_f32=saved["m_f32"],
                    dev_masters=dev_masters,
                    consume_saved=True,
                )
                if saved["own_w_cf"]:
                    ttnn.deallocate(saved["w_cf_pad"])
                if saved["own_w_ir"]:
                    ttnn.deallocate(saved["w_ir_pad"])
                if saved["m_f32_owned"] and saved["m_f32"] is not None:
                    ttnn.deallocate(saved["m_f32"])

            cap_info = saved.pop("_cap", None)
            if cap_info is not None:
                tkey, cap_ir, cap_cf, cap_m1, trunk_dtype = cap_info
                try:
                    self._capture_pair(
                        tkey,
                        ir_src=cap_ir, cf_src=cap_cf, m1_src=cap_m1,
                        ds_src=ds_i, dc_src=dc_out,
                        n_tok=n_tok, trunk_dtype=trunk_dtype, dev_masters=dev_masters,
                    )
                finally:
                    for t in (cap_ir, cap_cf, cap_m1):
                        _safe_dealloc(t)

            d_ir_pad_h = (
                read_sharded(d_ir_dyn_dev, self.device).float().reshape(world, n_tok, -1)
                if want_ir_dyn else None
            )
            d_cf_pad_h = (
                read_sharded(d_cf_dyn_dev, self.device).float().reshape(world, cf_n_seq, -1)
                if want_cf_dyn else None
            )
            ttnn.deallocate(d_ir_dyn_dev)
            ttnn.deallocate(d_cf_dyn_dev)
            out_grads = dict(zip(self._W_KEYS, dws))

        leaves: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        if want_ir_dyn and d_ir_pad_h is not None:
            leaves.append(saved["ir_dyn_cat"])
            grads.append(d_ir_pad_h[:, :, :n_ir_dyn].to(saved["ir_dyn_cat"].dtype))
        if want_cf_dyn and d_cf_pad_h is not None:
            leaves.append(saved["cf_dyn_cat"])
            if cf_is_2d:
                cf_mask = saved["cf_mask"]
                m_bool = cf_mask > 0.5
                has_v = m_bool.any(dim=-1)
                first_i = m_bool.to(torch.int64).argmax(dim=-1)
                g_cf = torch.zeros(
                    (world, n_tok, n_cf_dyn),
                    dtype=saved["cf_dyn_cat"].dtype,
                    device=saved["cf_dyn_cat"].device,
                )
                ex_v = torch.arange(world, device=cf_mask.device)[has_v]
                if ex_v.numel() > 0:
                    g_cf[ex_v, first_i[has_v]] = d_cf_pad_h[ex_v, 0, :n_cf_dyn].to(g_cf.dtype)
                grads.append(g_cf)
            else:
                grads.append(d_cf_pad_h[:, :, :n_cf_dyn].to(saved["cf_dyn_cat"].dtype))
        if leaves:
            torch.autograd.backward(leaves, grads)

        saved.clear()
        return out_grads

    def release(self) -> None:
        _safe_dealloc(self._p_ir_dyn)
        _safe_dealloc(self._p_cf_dyn)
        self._p_ir_dyn = None
        self._p_cf_dyn = None
        self._traces.clear()


class SPMDMeshTracer:
    """Manages fenced ``MeshTrace`` captures across all static phases of a multi-chip SPMD step.

    All captures share a single ``TraceScratch`` DRAM hole so intermediates written during replay
    can never alias live eager tensors (or saved activations between paired ``win_fwd`` and
    ``win_bwd_fold``). Any capture refusal gracefully marks only that key eager.
    """

    def __init__(
        self,
        device,
        *,
        enabled: bool = True,
        hole_per_bank: int = 1600 << 20,
        trace_win_pair: bool = True,
        trace_muon_ns: bool = True,
    ):
        self.device = device
        self.enabled = bool(enabled)
        self.trace_win_pair = bool(trace_win_pair)
        self.trace_muon_ns = bool(trace_muon_ns)
        self.hole_per_bank = int(hole_per_bank)
        self._hole_explicit = self.hole_per_bank not in (1600 << 20, 1850 << 20)
        self._hole_ready = not self.trace_win_pair
        self._scratch = None
        self._head_scratch = None
        self._head_hole_per_bank = 32 << 20
        self._last_win_pre_z_in = None
        self._last_win_pre_prev_z = None
        self._tids: list[Any] = []
        self._owned_slots: list[Any] = []
        self._owned_ids: set[int] = set()
        self._refold_state: Any = 0  # 0=unseen, "eager", or tid
        self._untaped_seen: dict[tuple, int] = {}
        self._untaped_traces: dict[tuple, Any] = {}  # key -> "eager" or dict(tid, ...)
        self._win_seen: dict[tuple, int] = {}
        self._win_grad_meta: dict[tuple, Tuple[list[str], list[str]]] = {}
        self._win_traces: dict[tuple, Any] = {}  # key -> "eager" or dict(tid_fwd, tid_bwd, ...)
        self._head_seen: dict[tuple, int] = {}
        self._head_traces: dict[tuple, Any] = {}
        self._ns_seen: dict[tuple, int] = {}
        self._ns_traces: dict[tuple, Any] = {}
        self._inplace_seen: dict[tuple, int] = {}
        self._inplace_traces: dict[tuple, Any] = {}
        self._inplace_slots: dict[tuple, list[Any]] = {}
        self.stats = {
            "refold_replay": 0,
            "untaped_replay": 0,
            "win_pair_replay": 0,
            "win_glue_replay": 0,
            "head_pair_replay": 0,
            "opt_body_replay": 0,
            "ag_unpack_replay": 0,
            "ns_replay": 0,
            "captures": 0,
            "refused": 0,
        }
        self.refusal_reasons: list[str] = []

    def _get_scratch(self):
        if self._scratch is None:
            from ..tenstorrent import TraceScratch
            try:
                self._scratch = TraceScratch(self.device, chunk=16 << 20)
            except TypeError:
                self._scratch = TraceScratch(self.device)
        return self._scratch

    def _get_head_scratch(self):
        if self._head_scratch is None:
            from ..tenstorrent import TraceScratch
            try:
                self._head_scratch = TraceScratch(self.device, chunk=16 << 20)
            except TypeError:
                self._head_scratch = TraceScratch(self.device)
        return self._head_scratch

    def _capture_runs(self, runs: Sequence[Callable[[], Any]], settle: Optional[Callable[[], None]] = None):
        sc = self._get_scratch()
        need = self.hole_per_bank // 2
        size = self.hole_per_bank
        tids = sc.capture(need, size, list(runs), settle=settle)
        if tids is None:
            raise RuntimeError(f"TraceScratch could not reserve {size >> 20} MiB/bank hole")
        self._tids.extend(tids)
        self.stats["captures"] += len(tids)
        return tids

    def _capture_head_runs(self, runs: Sequence[Callable[[], Any]], settle: Optional[Callable[[], None]] = None):
        """Capture ``DeviceHeads`` into its own 64 MiB/bank hole disjoint from ``win_pair``'s hole."""
        sc = self._get_head_scratch()
        need = self._head_hole_per_bank // 2
        size = self._head_hole_per_bank
        tids = sc.capture(need, size, list(runs), settle=settle)
        if tids is None:
            raise RuntimeError(f"Head TraceScratch could not reserve {size >> 20} MiB/bank hole")
        self._tids.extend(tids)
        self.stats["captures"] += len(tids)
        return tids

    def _track(self, *tensors):
        for t in tensors:
            if t is not None:
                self._owned_slots.append(t)
                self._owned_ids.add(id(t))

    # ---- T1: In-place refold + _t1_w refresh ----
    def run_refold(self, dfolds, dev_masters: Mapping[str, Any], dev_hook: Optional[Callable] = None) -> None:
        import ttnn

        if not self.enabled or self._refold_state == "eager":
            dfolds.refold(dev_masters, on_refold=dev_hook, in_place=self.enabled)
            return

        if self._refold_state == 0:
            # Step 0 warm eager pass (populates lazy _t1_w and compiles every refold kernel).
            dfolds.refold(dev_masters, on_refold=dev_hook, in_place=True)
            self._refold_state = 1
            return

        if self._refold_state == 1:
            if not self._hole_ready:
                dfolds.refold(dev_masters, on_refold=dev_hook, in_place=True)
                return
            ttnn.synchronize_device(self.device)
            try:
                tids = self._capture_runs([lambda: dfolds.refold(dev_masters, on_refold=dev_hook, in_place=True)])
                self._refold_state = tids[0]
            except Exception as exc:
                self._refold_state = "eager"
                self.stats["refused"] += 1
                self.refusal_reasons.append(f"refold:{type(exc).__name__}:{exc}")
                dfolds.refold(dev_masters, on_refold=dev_hook, in_place=True)
                return
            ttnn.execute_trace(self.device, self._refold_state, cq_id=0, blocking=False)
            self.stats["refold_replay"] += 1
            return

        ttnn.execute_trace(self.device, self._refold_state, cq_id=0, blocking=False)
        self.stats["refold_replay"] += 1

    # ---- T2 & T3: Untaped trunk forward (cand_trunk & win_pre), factored per recycle ----
    def _run_untaped_pass(
        self,
        tag: str,
        trunk,
        s_init,
        z_init,
        c_one,
        masks: Sequence[Any],
        zd,
        low,
        prev=None,
        *,
        reuse_init: bool = False,
        borrow_out: bool = False,
    ):
        """Run one recycle cycle matching ``Trunk.__call__`` bit-for-bit under MeshTrace."""
        import ttnn
        from .. import tenstorrent as T

        has_prev = prev is not None
        key = (
            tag,
            "pN" if has_prev else "p0",
            tuple(s_init.shape), str(s_init.dtype),
            tuple(z_init.shape), str(z_init.dtype),
            tuple(c_one.shape), str(c_one.dtype),
            str(zd), str(low),
            tuple(m is not None for m in masks),
        )

        def _call(si, zi, ci, mk_a, pr_a):
            with T.lever_scope(trunk._levers):
                zb = None
                if pr_a is None:
                    return trunk.run_pass(si, zi, ci, mk_a, zb=None, keep_inputs=True)
                s_in = trunk._recycle(si, pr_a[0], trunk.s_norm, trunk.s_proj, trunk.residual_dtype)
                z_rec = trunk._recycle(zi, pr_a[1], trunk.z_norm, trunk.z_proj, zd, low=low)
                if low is not None:
                    z_in, zb = z_rec
                else:
                    z_in = z_rec
                return trunk.run_pass(s_in, z_in, ci, mk_a, zb=zb)

        tr = self._untaped_traces.get(key)
        self._last_win_pre_z_in = None
        self._last_win_pre_prev_z = None
        if tr == "eager":
            s_e, z_e = _call(s_init, z_init, c_one, masks, prev)
            return s_e, z_e, False

        if isinstance(tr, dict):
            if not (reuse_init and tr.get("shared_p0_inputs")):
                ttnn.copy(s_init, tr["s_in"])
                ttnn.copy(z_init, tr["z_in"])
                for m, slot in zip(masks, tr["mk_in"]):
                    if slot is not None:
                        ttnn.copy(m, slot)
            ttnn.copy(c_one, tr["c_in"])
            if has_prev:
                if prev[0] is not tr["prev_s"]:
                    ttnn.copy(prev[0], tr["prev_s"])
                if prev[1] is not tr["prev_z"]:
                    ttnn.copy(prev[1], tr["prev_z"])
            ttnn.execute_trace(self.device, tr["tid"], cq_id=0, blocking=False)
            self.stats["untaped_replay"] += 1
            if borrow_out:
                return tr["s_out"], tr["z_out"], True
            s_ret = ttnn.clone(tr["s_out"])
            z_ret = ttnn.clone(tr["z_out"])
            if tr.get("shared_z_in"):
                self._last_win_pre_z_in = (id(z_init), tr["z_in"])
            if tr.get("shared_z_out"):
                self._last_win_pre_prev_z = (id(z_ret), tr["z_out"])
            return s_ret, z_ret, False

        seen = self._untaped_seen.get(key, 0)
        if seen == 0 or not self._hole_ready:
            self._untaped_seen[key] = 1
            s_e, z_e = _call(s_init, z_init, c_one, masks, prev)
            return s_e, z_e, False

        # Call 2: allocate fixed slots outside the hole, run once to size/populate outputs, capture.
        # For ``win_pre``:
        #   - ``pN`` (has_prev=True) reuses ``p0``'s ``s_in``/``z_in``/``mk_in`` and ``s_out``/``z_out``
        #     as its ``prev_s``/``prev_z`` (-422 MB DRAM even under pair_bfp8z, and skips redundant
        #     copies of s_init/z_init/masks and cycle-0->1 prev_z!).
        #   - ``p0`` reuses ``win_pair``'s persistent ``z_in`` and ``prev_in[1]`` when dtype matches.
        shared_s_in = None
        shared_z_in = None
        shared_mk_in = None
        shared_prev_s = None
        shared_prev_z = None
        shared_z_out = None
        shared_p0_inputs = False
        if has_prev:
            p0_tr = self._untaped_traces.get((tag, "p0") + key[2:])
            if isinstance(p0_tr, dict):
                shared_s_in = p0_tr["s_in"]
                shared_z_in = p0_tr["z_in"]
                shared_mk_in = p0_tr["mk_in"]
                shared_p0_inputs = True
                if tuple(p0_tr["s_out"].shape) == tuple(prev[0].shape) and p0_tr["s_out"].dtype == prev[0].dtype:
                    shared_prev_s = p0_tr["s_out"]
                if tuple(p0_tr["z_out"].shape) == tuple(prev[1].shape) and p0_tr["z_out"].dtype == prev[1].dtype:
                    shared_prev_z = p0_tr["z_out"]
        if tag == "win_pre" and (shared_z_in is None or (not has_prev and shared_z_out is None) or (has_prev and shared_prev_z is None)):
            z_shp, z_dt = tuple(z_init.shape), z_init.dtype
            for tw in self._win_traces.values():
                if not isinstance(tw, dict):
                    continue
                if shared_z_in is None:
                    wz = tw.get("z_in")
                    if wz is not None and tuple(wz.shape) == z_shp and wz.dtype == z_dt:
                        shared_z_in = wz
                if (shared_z_out is None and not has_prev) or (shared_prev_z is None and has_prev):
                    if tw.get("prev_in") is not None:
                        wpz = tw["prev_in"][1]
                        if (
                            wpz is not None
                            and wpz is not shared_z_in
                            and tuple(wpz.shape) == z_shp
                            and wpz.dtype == z_dt
                        ):
                            if not has_prev:
                                shared_z_out = wpz
                            else:
                                shared_prev_z = wpz
                if shared_z_in is not None and (shared_z_out is not None or shared_prev_z is not None):
                    break

        if shared_s_in is not None:
            s_in = shared_s_in
            if s_init is not s_in:
                ttnn.copy(s_init, s_in)
        else:
            s_in = ttnn.clone(s_init)
        if shared_z_in is not None:
            z_in = shared_z_in
            if z_init is not z_in:
                ttnn.copy(z_init, z_in)
        else:
            z_in = ttnn.clone(z_init)
        c_in = ttnn.clone(c_one)
        if has_prev and shared_prev_s is not None:
            prev_s = shared_prev_s
            if prev[0] is not prev_s:
                ttnn.copy(prev[0], prev_s)
        else:
            prev_s = ttnn.clone(prev[0]) if has_prev else None
        if has_prev and shared_prev_z is not None:
            prev_z = shared_prev_z
            if prev[1] is not prev_z:
                ttnn.copy(prev[1], prev_z)
        else:
            prev_z = ttnn.clone(prev[1]) if has_prev else None
        prev_in = (prev_s, prev_z) if has_prev else None
        if shared_mk_in is not None:
            mk_in = shared_mk_in
            for m, slot in zip(masks, mk_in):
                if slot is not None and m is not slot:
                    ttnn.copy(m, slot)
        else:
            mk_in = [None if m is None else ttnn.clone(m) for m in masks]
        s_w, z_w = _call(s_in, z_in, c_in, mk_in, prev_in)
        s_out = ttnn.clone(s_w)
        if (
            shared_z_out is not None
            and tuple(shared_z_out.shape) == tuple(z_w.shape)
            and shared_z_out.dtype == z_w.dtype
            and shared_z_out is not z_in
        ):
            z_out = shared_z_out
        else:
            shared_z_out = None
            z_out = ttnn.clone(z_w)
        # Warm ttnn.copy kernels eagerly for every output shape/dtype before entering trace capture.
        ttnn.copy(s_w, s_out)
        ttnn.copy(z_w, z_out)
        ttnn.synchronize_device(self.device)

        def _cap():
            sc, zc = _call(s_in, z_in, c_in, mk_in, prev_in)
            ttnn.copy(sc, s_out)
            ttnn.copy(zc, z_out)
            ttnn.deallocate(sc)
            ttnn.deallocate(zc)

        owned_new = [c_in, s_out]
        if shared_s_in is None:
            owned_new.append(s_in)
        if shared_z_in is None:
            owned_new.append(z_in)
        if shared_mk_in is None:
            owned_new.extend(mk_in)
        if shared_prev_s is None:
            owned_new.append(prev_s)
        if shared_prev_z is None:
            owned_new.append(prev_z)
        if shared_z_out is None:
            owned_new.append(z_out)
        try:
            tids = self._capture_runs([_cap])
            self._track(*owned_new)
            self._untaped_traces[key] = dict(
                tid=tids[0], s_in=s_in, z_in=z_in, c_in=c_in,
                prev_s=prev_s, prev_z=prev_z, mk_in=mk_in,
                s_out=s_out, z_out=z_out,
                shared_z_in=(shared_z_in is not None),
                shared_z_out=(shared_z_out is not None),
                shared_p0_inputs=shared_p0_inputs,
            )
        except Exception as exc:
            for t in owned_new:
                _safe_dealloc(t)
            self._untaped_traces[key] = "eager"
            self.stats["refused"] += 1
            self.refusal_reasons.append(f"untaped:{tag}:{key[1]}:{type(exc).__name__}:{exc}")

        return s_w, z_w, False

    def run_untaped_trunk(
        self,
        tag: str,
        trunk,
        s,
        z,
        cs: Sequence[Any],
        masks: Sequence[Any],
        *,
        return_penultimate: bool = False,
    ):
        import ttnn
        from .. import tenstorrent as T
        from ..rfd4.trunk import _masked_copy

        if not self.enabled:
            if return_penultimate:
                return trunk(s, z, cs, masks, return_penultimate=True)
            return trunk(s, z, cs, masks)

        with T.lever_scope(trunk._levers):
            res_mask = masks[4]
            zd = trunk.pair_dtype(masks)
            res_pair_mask_c = masks[5] if zd == trunk.residual_dtype else masks[3]
            s_init = _masked_copy(s, res_mask, trunk.residual_dtype, alias=True)
            z_init = _masked_copy(z, res_pair_mask_c, zd, alias=True)
            low = trunk.dtype if zd == ttnn.float32 and trunk.dtype == ttnn.bfloat16 else None
            do_final_mask = res_mask is not None and T.lever("mask_at_mix")

        last = len(cs) - 1
        cur_s, cur_z, cur_borrowed = self._run_untaped_pass(
            tag, trunk, s_init, z_init, cs[0], masks, zd, low, prev=None,
            reuse_init=False,
            borrow_out=(last > 0 and not return_penultimate),
        )
        p0_populated = cur_borrowed
        penult = (None, None)
        for i in range(1, len(cs)):
            want_borrow = (i < last) and not (return_penultimate and i == last - 1)
            nxt_s, nxt_z, nxt_borrowed = self._run_untaped_pass(
                tag, trunk, s_init, z_init, cs[i], masks, zd, low, prev=(cur_s, cur_z),
                reuse_init=p0_populated,
                borrow_out=want_borrow,
            )
            if return_penultimate and i == last:
                penult = (cur_s, cur_z)
            elif not cur_borrowed:
                ttnn.deallocate(cur_s)
                ttnn.deallocate(cur_z)
            cur_s, cur_z, cur_borrowed = nxt_s, nxt_z, nxt_borrowed

        if do_final_mask:
            with T.lever_scope(trunk._levers):
                ms = _masked_copy(cur_s, res_mask, trunk.residual_dtype)
                mz = _masked_copy(cur_z, res_pair_mask_c, zd)
                if not cur_borrowed:
                    ttnn.deallocate(cur_s)
                    ttnn.deallocate(cur_z)
                cur_s, cur_z, cur_borrowed = ms, mz, False
                if penult[0] is not None:
                    pm = masks[5] if penult[1].dtype == trunk.residual_dtype else masks[3]
                    ps = _masked_copy(penult[0], res_mask, penult[0].dtype)
                    pz = _masked_copy(penult[1], pm, penult[1].dtype)
                    ttnn.deallocate(penult[0])
                    ttnn.deallocate(penult[1])
                    penult = (ps, pz)

        for t, given in ((s_init, s), (z_init, z)):
            if t is not given:
                ttnn.deallocate(t)

        if return_penultimate:
            return cur_s, cur_z, penult
        return cur_s, cur_z

    # ---- T4: Paired win_last forward + (tape_bwd + dfolds.tape_backward) ----
    def win_pair_key(self, s_i_val, z_in_val, c_vals: Sequence[Any], m1: Sequence[Any], prev) -> tuple:
        return (
            prev is not None,
            tuple(m is not None for m in m1),
            tuple(s_i_val.shape), str(s_i_val.dtype),
            tuple(z_in_val.shape), str(z_in_val.dtype),
            len(c_vals),
        )

    def has_win_pair(self, key: tuple) -> bool:
        return self.enabled and self.trace_win_pair and isinstance(self._win_traces.get(key), dict)

    def find_win_pair_donor(self, key: tuple) -> Optional[dict]:
        """Return an existing captured ``win_pair`` trace matching shapes/dtypes (different ``prev``)."""
        if not self.enabled or not self.trace_win_pair or self._win_traces.get(key) == "eager":
            return None
        if key in self._win_traces:
            return None
        for other_key, tr in self._win_traces.items():
            if isinstance(tr, dict) and other_key[1:] == key[1:]:
                return tr
        return None

    def _warm_in_hole(
        self,
        runs: Sequence[Callable[[], Any]],
        settle: Optional[Callable[[], None]] = None,
    ) -> None:
        """Compile uncached kernels for a new variant inside the existing ``TraceScratch`` hole."""
        import ttnn

        sc = self._scratch
        if sc is None or sc.hole is None:
            return
        ballast = sc._fill()
        try:
            for t, _ in sc.held:
                ttnn.deallocate(t)
            sc.held = []
            for run in runs:
                run()
            ttnn.synchronize_device(self.device)
        finally:
            if settle is not None:
                settle()
            sc.held += sc._fill()
            for t, _ in ballast:
                ttnn.deallocate(t)

    def record_win_pair_meta(self, key: tuple, grad_names: Sequence[str], idle: Sequence[str]) -> None:
        """Record exact gradient-name and idle sets from an eager ``win_pair`` pass."""
        self._win_grad_meta[key] = (sorted(grad_names), list(idle))

    def capture_win_pair_direct(
        self,
        key: tuple,
        *,
        donor: dict,
        levers,
        winner,
        dfolds,
        dev_masters: Mapping[str, Any],
        s_i_val,
        z_in_val,
        c_vals: Sequence[Any],
        m1: Sequence[Any],
        prev,
    ) -> bool:
        """Capture a second ``win_pair`` variant (e.g. ``prev=True``) directly inside the open hole.

        Reuses all shared persistent I/O & gradient slots from ``donor`` (allocating only
        ``prev_slots`` and any cycle-only gradient slots missing from ``donor``) so multi-depth
        schedules never run a second eager pass outside the ``TraceScratch`` hole and never
        OOM/refuse after the first variant opens the hole.
        """
        import ttnn
        from .. import autograd as ag
        from .. import tenstorrent as T

        if not self.enabled or key in self._win_traces:
            return False

        s_i_slot = donor["s_i"]
        z_in_slot = donor["z_in"]
        c_slots = donor["c_in"]
        m1_slots = donor["m1_in"]
        s_out_slot = donor["s_out"]
        ds_out_slot = donor["ds_out"]
        d_s_i_slot = donor["d_s_i"]
        d_z_in_slot = donor["d_z_in"]
        d_c_slots = donor["d_c"]
        donor_grads = donor["dev_grads"]

        # Populate donor input slots with valid finite values from the current step.
        ttnn.copy(s_i_val, s_i_slot)
        ttnn.copy(z_in_val, z_in_slot)
        for cv, slot in zip(c_vals, c_slots):
            ttnn.copy(cv, slot)
        for mv, slot in zip(m1, m1_slots):
            if slot is not None:
                ttnn.copy(mv, slot)
        prev_slots = None if prev is None else (ttnn.clone(prev[0]), ttnn.clone(prev[1]))
        ttnn.synchronize_device(self.device)

        held: dict[str, Any] = {}
        extra_grad_slots: list[Any] = []

        def _run_fwd():
            with T.lever_scope(levers), ag.tape():
                s_leaf = ag.Tensor(s_i_slot, requires_grad=True)
                z_leaf = ag.Tensor(z_in_slot, requires_grad=True)
                c_leaves = [ag.Tensor(cs, requires_grad=True) for cs in c_slots]
                s_c, z_c = winner(s_leaf, z_leaf, c_leaves, m1_slots, prev=prev_slots)
            ttnn.copy(s_c.value, s_out_slot)
            held.update(
                s_c=s_c, z_c=z_c,
                s_leaf=s_leaf, z_leaf=z_leaf, c_leaves=c_leaves,
            )

        def _settle():
            _clear_capture_grads(dfolds, held)
            held.clear()
            ag.release_pins()
            gc.collect()

        # Ensure exact grad_names + idle are known AND all kernels for this variant are compiled.
        meta = self._win_grad_meta.get(key)
        need_warm = (self._win_seen.get(key, 0) == 0) or (meta is None)
        if need_warm:
            probed: dict[str, Any] = {}

            def _warm_bwd_probe():
                s_c = held["s_c"]
                z_c = held["z_c"]
                s_leaf = held["s_leaf"]
                z_leaf = held["z_leaf"]
                c_leaves = held["c_leaves"]
                seed = ttnn.clone(ds_out_slot)
                ag.backward([s_c], [seed])
                ttnn.deallocate(seed)
                _safe_dealloc(getattr(s_c, "value", s_c))
                _safe_dealloc(getattr(z_c, "value", z_c))
                _safe_dealloc(getattr(s_leaf.grad, "value", s_leaf.grad))
                s_leaf.grad = None
                _safe_dealloc(getattr(z_leaf.grad, "value", z_leaf.grad))
                z_leaf.grad = None
                for cl in c_leaves:
                    _safe_dealloc(getattr(cl.grad, "value", cl.grad))
                    cl.grad = None
                dg_c, idle_c = dfolds.tape_backward(dev_masters)
                probed["grad_names"] = sorted(dg_c.keys())
                probed["idle"] = list(idle_c)
                for g in dg_c.values():
                    _safe_dealloc(g)

            try:
                self._warm_in_hole([_run_fwd, _warm_bwd_probe], settle=_settle)
                self._win_seen[key] = 1
                meta = (probed["grad_names"], probed["idle"])
                self._win_grad_meta[key] = meta
            except Exception as exc:
                _settle()
                if prev_slots is not None:
                    for t in prev_slots:
                        _safe_dealloc(t)
                self._win_traces[key] = "eager"
                self.stats["refused"] += 1
                self.refusal_reasons.append(f"win_pair_direct_warm:{type(exc).__name__}:{exc}")
                return False

        grad_names, idle_list = meta
        # Reuse donor slots for shared grads; allocate fresh slots ONLY for cycle-only grads.
        dev_grad_slots: dict[str, Any] = {}
        for nm in grad_names:
            if nm in donor_grads:
                dev_grad_slots[nm] = donor_grads[nm]
            else:
                slot = ttnn.clone(dev_masters[nm])
                ttnn.copy(dev_masters[nm], slot)  # warm ttnn.copy for this shape eagerly
                dev_grad_slots[nm] = slot
                extra_grad_slots.append(slot)
        if extra_grad_slots:
            ttnn.synchronize_device(self.device)

        def _run_bwd_fold():
            s_c = held["s_c"]
            z_c = held["z_c"]
            s_leaf = held["s_leaf"]
            z_leaf = held["z_leaf"]
            c_leaves = held["c_leaves"]
            seed = ttnn.clone(ds_out_slot)
            ag.backward([s_c], [seed])
            ttnn.deallocate(seed)
            _safe_dealloc(getattr(s_c, "value", s_c))
            _safe_dealloc(getattr(z_c, "value", z_c))
            gs = getattr(s_leaf.grad, "value", s_leaf.grad)
            ttnn.copy(gs, d_s_i_slot)
            ttnn.deallocate(gs)
            s_leaf.grad = None
            gz = getattr(z_leaf.grad, "value", z_leaf.grad)
            ttnn.copy(gz, d_z_in_slot)
            ttnn.deallocate(gz)
            z_leaf.grad = None
            for cl, dcs in zip(c_leaves, d_c_slots):
                gc_ = getattr(cl.grad, "value", cl.grad)
                ttnn.copy(gc_, dcs)
                ttnn.deallocate(gc_)
                cl.grad = None
            dg_c, _idle_c = dfolds.tape_backward(dev_masters)
            for nm in grad_names:
                g = dg_c.pop(nm)
                ttnn.copy(g, dev_grad_slots[nm])
                ttnn.deallocate(g)
            for g in dg_c.values():
                _safe_dealloc(g)

        try:
            tids = self._capture_runs([_run_fwd, _run_bwd_fold], settle=_settle)
            if prev_slots is not None:
                self._track(*prev_slots)
            if extra_grad_slots:
                self._track(*extra_grad_slots)
            self._win_traces[key] = dict(
                tid_fwd=tids[0],
                tid_bwd=tids[1],
                s_i=s_i_slot,
                z_in=z_in_slot,
                c_in=c_slots,
                prev_in=prev_slots,
                m1_in=m1_slots,
                s_out=s_out_slot,
                ds_out=ds_out_slot,
                d_s_i=d_s_i_slot,
                d_z_in=d_z_in_slot,
                d_c=d_c_slots,
                dev_grads=dev_grad_slots,
                idle=list(idle_list),
            )
            return True
        except Exception as exc:
            _settle()
            if prev_slots is not None:
                for t in prev_slots:
                    _safe_dealloc(t)
            for t in extra_grad_slots:
                _safe_dealloc(t)
            self._win_traces[key] = "eager"
            self.stats["refused"] += 1
            self.refusal_reasons.append(f"win_pair_direct:{type(exc).__name__}:{exc}")
            return False

    def win_pair_should_capture(self, key: tuple) -> bool:
        if not self.enabled or not self.trace_win_pair or self._win_traces.get(key) == "eager":
            return False
        if key in self._win_traces:
            return False
        seen = self._win_seen.get(key, 0)
        if seen == 0:
            self._win_seen[key] = 1
            return False
        if self._scratch is None:
            from ..rfd4 import trunk_ckpt as _tc
            _tc.set_low_watermark(True)
        return True

    def replay_win_pair_fwd(self, key: tuple, s_i_val, z_in_val, c_vals: Sequence[Any], m1: Sequence[Any], prev):
        import ttnn

        tr = self._win_traces[key]
        last_z_in = self._last_win_pre_z_in
        last_prev_z = self._last_win_pre_prev_z
        self._last_win_pre_z_in = None
        self._last_win_pre_prev_z = None

        ttnn.copy(s_i_val, tr["s_i"])
        if last_z_in is None or last_z_in[0] != id(z_in_val) or last_z_in[1] is not tr["z_in"]:
            ttnn.copy(z_in_val, tr["z_in"])
        for cv, slot in zip(c_vals, tr["c_in"]):
            ttnn.copy(cv, slot)
        if prev is not None and tr["prev_in"] is not None:
            ttnn.copy(prev[0], tr["prev_in"][0])
            if (
                last_prev_z is None
                or last_prev_z[0] != id(prev[1])
                or last_prev_z[1] is not tr["prev_in"][1]
            ):
                ttnn.copy(prev[1], tr["prev_in"][1])
        for mv, slot in zip(m1, tr["m1_in"]):
            if slot is not None:
                ttnn.copy(mv, slot)
        ttnn.execute_trace(self.device, tr["tid_fwd"], cq_id=0, blocking=False)
        return tr["s_out"]

    def replay_win_pair_bwd_fold(self, key: tuple, ds_out):
        import ttnn

        tr = self._win_traces[key]
        ttnn.copy(ds_out, tr["ds_out"])
        if id(ds_out) not in self._owned_ids:
            ttnn.deallocate(ds_out)
        ttnn.execute_trace(self.device, tr["tid_bwd"], cq_id=0, blocking=False)
        self.stats["win_pair_replay"] += 1
        return tr["d_s_i"], tr["d_z_in"], tr["d_c"], tr["dev_grads"], tr["idle"]

    def _tune_hole_for_win_pair(self, z_in_val) -> None:
        """Auto-size ``hole_per_bank`` before the first ``win_pair`` capture when not explicitly set.

        Queries ``largest_contiguous_bytes_free_per_bank`` so ``mbs=4`` reclaims unused DRAM up to
        2240 MiB/bank (unlocking partial un-checkpointing) while ``mbs=6/8`` leave enough outside-hole
        headroom for eager ``PairBuilder`` backward and persistent trace slots.
        """
        import ttnn

        if self._hole_explicit:
            return
        if self._scratch is not None and getattr(self._scratch, "hole", None) is not None:
            return
        try:
            mbs = int(z_in_val.shape[0])
        except Exception:
            return
        if mbs < 4:
            return
        try:
            mv = ttnn.get_memory_view(self.device, ttnn.BufferType.DRAM)
            free_pb = int(getattr(mv, "total_bytes_free_per_bank", 0))
            lcf_pb = int(getattr(mv, "largest_contiguous_bytes_free_per_bank", 0))
        except Exception:
            return
        if free_pb <= 0:
            free_pb = lcf_pb
        if free_pb <= 0:
            return
        chunk = 16 << 20
        if mbs <= 4:
            # Reserve 144 MiB/bank outside the hole (sufficient after eliminating the redundant
            # 48 MiB/bank dz_c = ttnn.clone(d_z_in) in rfd4_run.py). Accounts for resident
            # DeviceAE weights (~33 MiB/bank in live production):
            # - live hifi4 + DeviceAE (free=2574..2576) -> 2416 MiB/bank (+14 MiB/bank inside-hole margin)
            # - live hifi2 + DeviceAE (free=2586..2588) -> 2432 MiB/bank (+8 MiB/bank inside-hole margin)
            # - no-AE hifi4/hifi2 (free=2607..2619) -> capped at 2432 MiB/bank (175+ MiB/bank outside)
            reserve_pb, cap_pb = 152 << 20, 2432 << 20
        elif mbs <= 6:
            reserve_pb, cap_pb = 768 << 20, 1664 << 20
        else:
            reserve_pb, cap_pb = 896 << 20, 1536 << 20
        avail = max(0, free_pb - reserve_pb)
        if lcf_pb > 0:
            avail = min(avail, lcf_pb)
        tuned = min(cap_pb, (avail // chunk) * chunk)
        self.stats["win_pair_free_mib_pb"] = free_pb >> 20
        self.stats["win_pair_lcf_mib_pb"] = lcf_pb >> 20
        if tuned >= (1024 << 20):
            self.hole_per_bank = tuned
            self.stats["win_pair_hole_mib_pb"] = tuned >> 20

    def capture_win_pair(
        self,
        key: tuple,
        *,
        levers,
        winner,
        dfolds,
        dev_masters: Mapping[str, Any],
        s_i_val,
        z_in_val,
        c_vals: Sequence[Any],
        m1: Sequence[Any],
        prev,
        s_out_ref,
        ds_out_ref,
        d_s_i_ref,
        d_z_in_ref,
        d_c_refs: Sequence[Any],
        trunk_dev_grads_ref: Mapping[str, Any],
        idle_ref: Sequence[Any],
    ) -> bool:
        """Capture paired ``(tid_fwd, tid_bwd)`` sharing one fenced hole with live saved activations."""
        import ttnn
        from .. import autograd as ag
        from .. import tenstorrent as T

        if not self.enabled or key in self._win_traces:
            return False

        # Allocate persistent input/output slots OUTSIDE the TraceScratch hole.
        s_i_slot = ttnn.clone(s_i_val)
        z_in_slot = ttnn.clone(z_in_val)
        c_slots = [ttnn.clone(cv) for cv in c_vals]
        prev_slots = None if prev is None else (ttnn.clone(prev[0]), ttnn.clone(prev[1]))
        m1_slots = [None if mv is None else ttnn.clone(mv) for mv in m1]
        s_out_slot = ttnn.clone(s_out_ref)
        ds_out_slot = ttnn.clone(ds_out_ref)
        d_s_i_slot = ttnn.clone(d_s_i_ref)
        d_z_in_slot = ttnn.clone(d_z_in_ref)
        d_c_slots = [ttnn.clone(dc) for dc in d_c_refs]
        grad_names = sorted(trunk_dev_grads_ref.keys())
        dev_grad_slots = {nm: ttnn.clone(trunk_dev_grads_ref[nm]) for nm in grad_names}
        # Warm ttnn.copy kernels eagerly for every output shape/dtype before trace capture.
        ttnn.copy(s_out_ref, s_out_slot)
        ttnn.copy(d_s_i_ref, d_s_i_slot)
        ttnn.copy(d_z_in_ref, d_z_in_slot)
        for dc, dcs in zip(d_c_refs, d_c_slots):
            ttnn.copy(dc, dcs)
        for nm in grad_names:
            ttnn.copy(trunk_dev_grads_ref[nm], dev_grad_slots[nm])
        ttnn.synchronize_device(self.device)

        held: dict[str, Any] = {}

        def _run_fwd():
            with T.lever_scope(levers), ag.tape():
                s_leaf = ag.Tensor(s_i_slot, requires_grad=True)
                z_leaf = ag.Tensor(z_in_slot, requires_grad=True)
                c_leaves = [ag.Tensor(cs, requires_grad=True) for cs in c_slots]
                s_c, z_c = winner(s_leaf, z_leaf, c_leaves, m1_slots, prev=prev_slots)
            ttnn.copy(s_c.value, s_out_slot)
            held.update(
                s_c=s_c, z_c=z_c,
                s_leaf=s_leaf, z_leaf=z_leaf, c_leaves=c_leaves,
            )

        def _run_bwd_fold():
            s_c = held["s_c"]
            z_c = held["z_c"]
            s_leaf = held["s_leaf"]
            z_leaf = held["z_leaf"]
            c_leaves = held["c_leaves"]
            seed = ttnn.clone(ds_out_slot)
            ag.backward([s_c], [seed])
            ttnn.deallocate(seed)
            _safe_dealloc(getattr(s_c, "value", s_c))
            _safe_dealloc(getattr(z_c, "value", z_c))
            gs = getattr(s_leaf.grad, "value", s_leaf.grad)
            ttnn.copy(gs, d_s_i_slot)
            ttnn.deallocate(gs)
            s_leaf.grad = None
            gz = getattr(z_leaf.grad, "value", z_leaf.grad)
            ttnn.copy(gz, d_z_in_slot)
            ttnn.deallocate(gz)
            z_leaf.grad = None
            for cl, dcs in zip(c_leaves, d_c_slots):
                gc_ = getattr(cl.grad, "value", cl.grad)
                ttnn.copy(gc_, dcs)
                ttnn.deallocate(gc_)
                cl.grad = None
            dg_c, _idle_c = dfolds.tape_backward(dev_masters)
            for nm in grad_names:
                g = dg_c.pop(nm)
                ttnn.copy(g, dev_grad_slots[nm])
                ttnn.deallocate(g)
            for g in dg_c.values():
                _safe_dealloc(g)

        def _settle():
            tape_cm = held.pop("tape_cm", None)
            lev_cm = held.pop("lev_cm", None)
            _clear_capture_grads(dfolds, held)
            held.clear()
            if tape_cm is not None:
                try:
                    tape_cm.__exit__(None, None, None)
                except Exception:
                    pass
            if lev_cm is not None:
                try:
                    lev_cm.__exit__(None, None, None)
                except Exception:
                    pass
            ag.release_pins()
            gc.collect()

        try:
            from ..rfd4 import trunk_ckpt as _tc
            _tc.set_low_watermark(False)
            self._tune_hole_for_win_pair(z_in_val)
            tids = self._capture_runs([_run_fwd, _run_bwd_fold], settle=_settle)
            self._hole_ready = True
            self._track(
                s_i_slot, z_in_slot, *c_slots, *(prev_slots or ()), *m1_slots,
                s_out_slot, ds_out_slot, d_s_i_slot, d_z_in_slot, *d_c_slots,
                *dev_grad_slots.values(),
            )
            self._win_traces[key] = dict(
                tid_fwd=tids[0],
                tid_bwd=tids[1],
                s_i=s_i_slot,
                z_in=z_in_slot,
                c_in=c_slots,
                prev_in=prev_slots,
                m1_in=m1_slots,
                s_out=s_out_slot,
                ds_out=ds_out_slot,
                d_s_i=d_s_i_slot,
                d_z_in=d_z_in_slot,
                d_c=d_c_slots,
                dev_grads=dev_grad_slots,
                idle=list(idle_ref),
            )
            return True
        except Exception as exc:
            _settle()
            for t in (
                s_i_slot, z_in_slot, *c_slots, *(prev_slots or ()), *m1_slots,
                s_out_slot, ds_out_slot, d_s_i_slot, d_z_in_slot, *d_c_slots,
                *dev_grad_slots.values(),
            ):
                _safe_dealloc(t)
            if self._scratch is not None and not self._tids:
                try:
                    self._scratch.release()
                except Exception:
                    pass
                self._scratch = None
                # Cap hole for subsequent small non-trunk traces so eager win_pair is not starved.
                self.hole_per_bank = min(self.hole_per_bank, 512 << 20)
            self._hole_ready = True
            self._win_traces[key] = "eager"
            self.stats["refused"] += 1
            self.refusal_reasons.append(f"win_pair:{type(exc).__name__}:{exc}")
            return False

    # ---- T4b: Paired MeshTrace for DeviceHeads (disjoint 64 MiB/bank hole, safe mid-win_pair) ----
    @staticmethod
    def head_pair_key(s_raw, dh, run_seq: bool) -> tuple:
        def _addr(t):
            return t.buffer_address() if hasattr(t, "buffer_address") else id(t)

        w_attrs = ("ca_norm_w", "ca_w", "ll_norm_w", "ll_w", "seq_norm_w", "seq_w", "ins_q_w", "ins_k_w")
        w_addrs = tuple(_addr(getattr(dh, a)) for a in w_attrs if getattr(dh, a, None) is not None)
        return (
            tuple(int(d) for d in s_raw.shape),
            str(s_raw.dtype),
            bool(run_seq),
            w_addrs,
        )

    def has_head_pair(self, key: tuple) -> bool:
        return isinstance(self._head_traces.get(key), dict)

    def head_pair_should_capture(self, key: tuple) -> bool:
        if not self.enabled or not self._hole_ready or self._head_traces.get(key) == "eager":
            return False
        return key not in self._head_traces

    def replay_head_pair_fwd(self, key: tuple, s_raw, emit_ca, emit_ll, pad_m):
        import ttnn

        tr = self._head_traces[key]
        ttnn.copy(s_raw, tr["s_in"])
        ttnn.copy(emit_ca, tr["emit_ca"])
        ttnn.copy(emit_ll, tr["emit_ll"])
        if tr["pad_m"] is not None and pad_m is not None:
            ttnn.copy(pad_m, tr["pad_m"])
        ttnn.execute_trace(self.device, tr["tid_fwd"], cq_id=0, blocking=False)
        self.stats["head_pair_replay"] += 1
        return tr["ca_out"], tr["ll_out"], tr["seq_out"], tr["ins_out"]

    def replay_head_pair_bwd(self, key: tuple, d_ca, d_ll, d_seq, d_ins):
        import ttnn

        tr = self._head_traces[key]
        ttnn.copy(d_ca, tr["d_ca"])
        ttnn.copy(d_ll, tr["d_ll"])
        if tr["d_seq"] is not None:
            ttnn.copy(d_seq, tr["d_seq"])
        ttnn.copy(d_ins, tr["d_ins"])
        ttnn.execute_trace(self.device, tr["tid_bwd"], cq_id=0, blocking=False)
        return tr["ds_out"], tr["head_grads"]

    def capture_head_pair(
        self,
        key: tuple,
        *,
        dh,
        dfolds,
        dev_masters: Mapping[str, Any],
        s_val,
        emit_ca,
        emit_ll,
        pad_m,
        ca_ref,
        ll_ref,
        seq_ref,
        ins_ref,
        d_ca_ref,
        d_ll_ref,
        d_seq_ref,
        d_ins_ref,
        ds_ref,
        head_grads_ref: Mapping[str, Any],
        run_seq: bool,
    ) -> bool:
        """Capture paired (DeviceHeads fwd, bwd+fold) into disjoint 64 MiB/bank ``_head_scratch``."""
        import gc
        import ttnn
        from .. import autograd as ag

        if not self.enabled or not self._hole_ready:
            return False

        owned_local: list[Any] = []

        def _mk(t):
            if t is None:
                return None
            c = ttnn.clone(t)
            ttnn.copy(t, c)
            owned_local.append(c)
            return c

        held: dict[str, Any] = {}

        def _settle():
            _clear_capture_grads(dfolds, held)
            held.clear()
            ag.release_pins()
            gc.collect()

        try:
            s_in = _mk(s_val)
            eca_in = _mk(emit_ca)
            ell_in = _mk(emit_ll)
            pm_in = _mk(pad_m) if run_seq else None
            ca_out = _mk(ca_ref)
            ll_out = _mk(ll_ref)
            seq_out = _mk(seq_ref) if run_seq else None
            ins_out = _mk(ins_ref)
            d_ca_in = _mk(d_ca_ref)
            d_ll_in = _mk(d_ll_ref)
            d_seq_in = _mk(d_seq_ref) if run_seq else None
            d_ins_in = _mk(d_ins_ref)
            ds_out = _mk(ds_ref)
            grad_names = sorted(head_grads_ref.keys())
            head_grad_slots = {nm: _mk(head_grads_ref[nm]) for nm in grad_names}
            ttnn.synchronize_device(self.device)

            def _run_fwd():
                with ag.tape():
                    s_leaf = ag.Tensor(s_in, requires_grad=True)
                    o = dh(s_leaf, None, insertion=True, sequence=run_seq, masks_dev=(eca_in, ell_in, pm_in))
                ca_t = next(iter(o["bb_ca"].values()))
                ll_t = next(iter(o["local_latents"].values()))
                seq_t = o["sequence"]["logits"] if run_seq else None
                ins_t = o["insertion"]["logits"]
                ttnn.copy(getattr(ca_t, "value", ca_t), ca_out)
                ttnn.copy(getattr(ll_t, "value", ll_t), ll_out)
                if run_seq:
                    ttnn.copy(getattr(seq_t, "value", seq_t), seq_out)
                ttnn.copy(getattr(ins_t, "value", ins_t), ins_out)
                held.update(s_leaf=s_leaf, ca_t=ca_t, ll_t=ll_t, seq_t=seq_t, ins_t=ins_t)

            def _run_bwd_fold():
                s_leaf = held["s_leaf"]
                outs = [held["ca_t"], held["ll_t"]]
                seeds = [ttnn.clone(d_ca_in), ttnn.clone(d_ll_in)]
                if run_seq:
                    outs.append(held["seq_t"])
                    seeds.append(ttnn.clone(d_seq_in))
                outs.append(held["ins_t"])
                seeds.append(ttnn.clone(d_ins_in))
                ag.backward(outs, seeds)
                for sd in seeds:
                    ttnn.deallocate(sd)
                for ot in outs:
                    _safe_dealloc(getattr(ot, "value", ot))
                gs = getattr(s_leaf.grad, "value", s_leaf.grad)
                ttnn.copy(gs, ds_out)
                ttnn.deallocate(gs)
                s_leaf.grad = None
                dg_c, _ = dfolds.tape_backward(dev_masters)
                for nm in grad_names:
                    g = dg_c.pop(nm)
                    ttnn.copy(g, head_grad_slots[nm])
                    ttnn.deallocate(g)
                for g in dg_c.values():
                    _safe_dealloc(g)

            # Warm kernels + ttnn.copy eagerly once before capture (prevents cold JIT inside capture).
            _run_fwd()
            _run_bwd_fold()
            _settle()
            ttnn.synchronize_device(self.device)

            tids = self._capture_head_runs([_run_fwd, _run_bwd_fold], settle=_settle)
            self._track(*owned_local)
            self._head_traces[key] = {
                "tid_fwd": tids[0],
                "tid_bwd": tids[1],
                "s_in": s_in,
                "emit_ca": eca_in,
                "emit_ll": ell_in,
                "pad_m": pm_in,
                "ca_out": ca_out,
                "ll_out": ll_out,
                "seq_out": seq_out,
                "ins_out": ins_out,
                "d_ca": d_ca_in,
                "d_ll": d_ll_in,
                "d_seq": d_seq_in,
                "d_ins": d_ins_in,
                "ds_out": ds_out,
                "head_grads": head_grad_slots,
            }
            return True
        except Exception as exc:
            _settle()
            for t in owned_local:
                _safe_dealloc(t)
            self._head_traces[key] = "eager"
            self.stats["refused"] += 1
            self.refusal_reasons.append(f"head_pair:{type(exc).__name__}:{exc}")
            return False

    # ---- T5a: Traced batch of sharded Muon Newton-Schulz loops (zero dynamic scalars) ----
    def run_muon_ns_batch(
        self,
        key: tuple,
        u_list: Sequence[Any],
        run_fn: Callable[[Sequence[Any]], list[Any]],
    ) -> list[Any]:
        import ttnn

        if not self.enabled or not self.trace_muon_ns:
            return run_fn(u_list)

        tr = self._ns_traces.get(key)
        if tr == "eager":
            return run_fn(u_list)

        if isinstance(tr, dict):
            for u, slot in zip(u_list, tr["u_in"]):
                ttnn.copy(u, slot)
            ttnn.execute_trace(self.device, tr["tid"], cq_id=0, blocking=False)
            self.stats["ns_replay"] += 1
            return [ttnn.clone(o) for o in tr["o_out"]]

        seen = self._ns_seen.get(key, 0)
        if seen == 0 or not self._hole_ready:
            self._ns_seen[key] = 1
            return run_fn(u_list)

        u_in = [ttnn.clone(u) for u in u_list]
        o_warm = run_fn(u_in)
        o_out = [ttnn.clone(o) for o in o_warm]
        # Warm ttnn.copy kernels for every bucket shape/dtype before trace capture.
        for ow, oo in zip(o_warm, o_out):
            ttnn.copy(ow, oo)
        ttnn.synchronize_device(self.device)

        def _cap():
            os_c = run_fn(u_in)
            for oc, slot in zip(os_c, o_out):
                ttnn.copy(oc, slot)
                ttnn.deallocate(oc)

        try:
            tids = self._capture_runs([_cap])
            self._track(*u_in, *o_out)
            self._ns_traces[key] = dict(tid=tids[0], u_in=u_in, o_out=o_out)
        except Exception as exc:
            for t in (*u_in, *o_out):
                _safe_dealloc(t)
            self._ns_traces[key] = "eager"
            self.stats["refused"] += 1
            self.refusal_reasons.append(f"muon_ns:{type(exc).__name__}:{exc}")
        return o_warm

    # ---- T5b: Generic in-place MeshTrace (SPMDZero1Step body + AG unpack) ----
    def run_in_place_trace(
        self,
        tag: str,
        key: tuple,
        inputs: Sequence[Any],
        body_fn: Callable[[Sequence[Any]], None],
        *,
        extra_owned: Sequence[Any] = (),
        warm_key: Any = None,
        share_slots_key: Any = None,
    ) -> bool:
        """Warm, capture, and replay an in-place MeshTrace mutating persistent device state.

        Semantics guarantee ``body_fn`` executes on hardware EXACTLY ONCE per call (never twice
        on capture — ``begin_trace_capture`` records without executing, then ``execute_trace``
        runs the recorded trace once for the current step). Returns ``True`` when handled (warm,
        capture+execute, or replay) and ``False`` when disabled/refused so caller runs eager.

        Optional ``warm_key`` decouples kernel-warmth tracking from exact ``key`` so variant
        masks (e.g. ``opt_body`` at ``d==1`` vs ``d>=2``) capture on first encounter once the
        tag's kernels are warm. Optional ``share_slots_key`` reuses persistent staging ``slots``
        across non-overlapping variants with identical input tensor signatures (zero extra DRAM).
        """
        import ttnn

        if not self.enabled:
            return False
        full_key = (tag, key)
        w_key = full_key if warm_key is None else (tag, warm_key)
        tr = self._inplace_traces.get(full_key)
        if tr == "eager":
            return False

        if isinstance(tr, dict):
            for src, dst in zip(inputs, tr["slots"]):
                ttnn.copy(src, dst)
            ttnn.execute_trace(self.device, tr["tid"], cq_id=0, blocking=False)
            stat_k = f"{tag}_replay"
            self.stats[stat_k] = self.stats.get(stat_k, 0) + 1
            return True

        seen = self._inplace_seen.get(w_key, 0)
        if seen == 0 or not self._hole_ready:
            # Warm step: executes body_fn ONCE eagerly, compiling all kernels & ttnn.copy shapes.
            body_fn(inputs)
            self._inplace_seen[w_key] = 1
            return True

        s_key = None if share_slots_key is None else (tag, share_slots_key)
        shared_existing = self._inplace_slots.get(s_key) if s_key is not None else None
        if shared_existing is not None:
            slots = shared_existing
            owns_new_slots = False
        else:
            slots = [ttnn.clone(x) for x in inputs]
            owns_new_slots = True
        for x, sl in zip(inputs, slots):
            ttnn.copy(x, sl)
        ttnn.synchronize_device(self.device)

        try:
            tids = self._capture_runs([lambda: body_fn(slots)])
            if owns_new_slots:
                self._track(*slots)
                if s_key is not None:
                    self._inplace_slots[s_key] = slots
            if extra_owned:
                self._track(*extra_owned)
            self._inplace_traces[full_key] = dict(tid=tids[0], slots=slots)
        except Exception as exc:
            if owns_new_slots:
                for t in slots:
                    _safe_dealloc(t)
            self._inplace_traces[full_key] = "eager"
            self.stats["refused"] += 1
            self.refusal_reasons.append(f"{tag}:{type(exc).__name__}:{exc}")
            # Capture failed before hardware ran; apply this step once eagerly.
            body_fn(inputs)
            return True

        ttnn.execute_trace(self.device, tids[0], cq_id=0, blocking=False)
        stat_k = f"{tag}_replay"
        self.stats[stat_k] = self.stats.get(stat_k, 0) + 1
        return True

    def release(self) -> None:
        import ttnn

        for tid in self._tids:
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._tids.clear()
        for t in self._owned_slots:
            _safe_dealloc(t)
        self._owned_slots.clear()
        self._owned_ids.clear()
        if self._scratch is not None:
            try:
                self._scratch.release()
            except Exception:
                pass
            self._scratch = None
        if self._head_scratch is not None:
            try:
                self._head_scratch.release()
            except Exception:
                pass
            self._head_scratch = None
        self._refold_state = 0
        self._untaped_traces.clear()
        self._win_traces.clear()
        self._head_traces.clear()
        self._ns_traces.clear()
        self._inplace_traces.clear()
        self._inplace_seen.clear()
        self._inplace_slots.clear()
        self._last_win_pre_z_in = None
        self._last_win_pre_prev_z = None
