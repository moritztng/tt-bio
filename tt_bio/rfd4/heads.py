"""Device-resident RFD4 output heads.

Runs the four FlowGlue readouts (``bb_ca``, ``local_latents``, ``sequence``,
``insertion``) directly on Tenstorrent in float32 using production ``ttnn``
verbs (``rms_norm``, ``matmul``, ``multiply``). Dispatched in place from
:meth:`tt_bio.rfd4.network.FlowGlue.heads` whenever ``s`` is a device tensor:
with taping off it executes raw ``ttnn`` (byte-identical A/A); with taping on,
``taped_ttnn`` shims this module's ``ttnn`` binding in place without a taped
twin.

Training-side on-card losses live in :mod:`tt_bio.train.rfd4_heads` so this
inference module never imports the training stack.
"""

from __future__ import annotations

import numpy as np
import torch
import ttnn

from .. import ops

EPS = 1e-5


def _f32_ckc():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _pad_1d(arr: np.ndarray, n_pad: int, fill: float = 0.0) -> np.ndarray:
    """Pad [b, n] -> [b, n_pad] along axis 1 with ``fill``."""
    b, n = arr.shape
    if n == n_pad:
        return arr
    out = np.full((b, n_pad), fill, dtype=arr.dtype)
    out[:, :n] = arr
    return out


def _as_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _split2_mm(a, b, dtype, ckc, *, transpose_b: bool = False):
    """Exact fp32 matmul via bf16 hi+lo split using production ``ttnn`` verbs.

    Blackhole ``ttnn.matmul`` unpacks ``float32`` operands as ``bfloat16``
    (~4e-3 rel_l2 over the 3-matmul insertion head chain, shifting small ~4e-3
    CE losses by >1.5%). Splitting ``a = a_hi + a_lo`` and ``b = b_hi + b_lo``
    into bf16 pairs recovers ~15-bit mantissa accuracy (~1e-5 rel_l2). Under an
    active tape, ``a_lo`` and ``b_lo`` are computed with the tape suspended so
    they stay detached constants and backward accumulates
    ``g @ (b_hi + b_lo)^T`` and ``(a_hi + a_lo)^T @ g`` cleanly in fp32 without
    bf16 cancellation.
    """
    if dtype != ttnn.float32:
        return ttnn.matmul(
            a, b, transpose_b=transpose_b, dtype=dtype, compute_kernel_config=ckc,
        )
    a_hi = ttnn.typecast(a, ttnn.bfloat16)
    b_hi = ttnn.typecast(b, ttnn.bfloat16)
    with ops.suspend_tape():
        a_raw = getattr(a, "value", a)
        b_raw = getattr(b, "value", b)
        a_hi_raw = getattr(a_hi, "value", a_hi)
        b_hi_raw = getattr(b_hi, "value", b_hi)
        a_hi32 = ttnn.typecast(a_hi_raw, ttnn.float32)
        a_lo32 = ttnn.subtract(a_raw, a_hi32)
        ttnn.deallocate(a_hi32)
        a_lo = ttnn.typecast(a_lo32, ttnn.bfloat16)
        ttnn.deallocate(a_lo32)
        b_hi32 = ttnn.typecast(b_hi_raw, ttnn.float32)
        b_lo32 = ttnn.subtract(b_raw, b_hi32)
        ttnn.deallocate(b_hi32)
        b_lo = ttnn.typecast(b_lo32, ttnn.bfloat16)
        ttnn.deallocate(b_lo32)
    m0 = ttnn.matmul(
        a_hi, b_hi, transpose_b=transpose_b, dtype=dtype, compute_kernel_config=ckc,
    )
    m1 = ttnn.matmul(
        a_hi, b_lo, transpose_b=transpose_b, dtype=dtype, compute_kernel_config=ckc,
    )
    m2 = ttnn.matmul(
        a_lo, b_hi, transpose_b=transpose_b, dtype=dtype, compute_kernel_config=ckc,
    )
    m01 = ttnn.add(m0, m1)
    out = ttnn.add(m01, m2)
    if not ops.taping():
        for t in (a_hi, b_hi, a_lo, b_lo, m0, m1, m2, m01):
            ttnn.deallocate(t)
    return out


def _split2_mm_pre(a_hi, a_lo, b_hi, b_lo, dtype, ckc, *, transpose_b: bool = False):
    """Exact fp32 matmul from pre-split bf16 (hi, lo) pairs (untaped inference fast path)."""
    m0 = ttnn.matmul(a_hi, b_hi, transpose_b=transpose_b, dtype=dtype, compute_kernel_config=ckc)
    m1 = ttnn.matmul(a_hi, b_lo, transpose_b=transpose_b, dtype=dtype, compute_kernel_config=ckc)
    m2 = ttnn.matmul(a_lo, b_hi, transpose_b=transpose_b, dtype=dtype, compute_kernel_config=ckc)
    m01 = ttnn.add(m0, m1)
    out = ttnn.add(m01, m2)
    for t in (m0, m1, m2, m01):
        ttnn.deallocate(t)
    return out


class DeviceHeads:
    """On-card FlowGlue heads in float32.

    Constructed from a :class:`FlowGlue` instance. When ``state`` is supplied
    (e.g. the leaf dict from ``Folds.recording()`` or ``DeviceFolds.recording()``),
    weights are read through ``state["glue.<key>"]`` so folds track every head
    weight automatically for on-card ``fold_bwd`` and ``refold``.
    """

    def __init__(self, glue, device, *, state: dict | None = None,
                 dtype=None, compute_kernel_config=None):
        self.device = device
        self.dtype = dtype if dtype is not None else ttnn.float32
        self.ckc = compute_kernel_config if compute_kernel_config is not None else _f32_ckc()
        self.cfg = dict(glue.cfg)
        self.sequence_readout_enabled = bool(glue.sequence_readout_enabled)
        self.sequence_readout_detach = bool(getattr(glue, "sequence_readout_detach", True))
        self._insertion_head_scale = float(glue._insertion_head_scale)

        def get_w(key: str, fallback: torch.Tensor) -> torch.Tensor:
            if state is not None and f"glue.{key}" in state:
                return state[f"glue.{key}"]
            return fallback

        def up_norm(w: torch.Tensor):
            return ttnn.from_torch(w, dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=device)

        def up_lin(w: torch.Tensor):
            # Linear weight is [out, in]; upload transposed [in, out] for s @ W.
            return ttnn.from_torch(w.t(), dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=device)

        self.ca_norm_w = up_norm(get_w("ca_linear.0.weight", glue.ca_linear[0].weight))
        self.ca_w = up_lin(get_w("ca_linear.1.weight", glue.ca_linear[1].weight))

        self.ll_norm_w = up_norm(
            get_w("local_latents_linear.0.weight", glue.local_latents_linear[0].weight))
        self.ll_w = up_lin(
            get_w("local_latents_linear.1.weight", glue.local_latents_linear[1].weight))

        if self.sequence_readout_enabled:
            self.seq_norm_w = up_norm(
                get_w("sequence_readout.0.weight", glue.sequence_readout[0].weight))
            self.seq_w = up_lin(
                get_w("sequence_readout.1.weight", glue.sequence_readout[1].weight))
        else:
            self.seq_norm_w = None
            self.seq_w = None

        self.ins_q_w = up_lin(get_w("insertion_q_proj.weight", glue.insertion_q_proj.weight))
        self.ins_k_w = up_lin(get_w("insertion_k_proj.weight", glue.insertion_k_proj.weight))

        # Static inference fast path: fold RMSNorm weights into the linear weights and pre-split
        # fp32 weights into bf16 (hi, lo) pairs so untaped inference steps run one RMSNorm, one
        # packed [bb_ca | local_latents] matmul, and one PCIe download instead of three.
        self._ll_dim = int(glue.local_latents_linear[1].weight.shape[0])
        self._ca_ll_hi = self._ca_ll_lo = None
        self._seq_hi = self._seq_lo = None
        if state is None and self.dtype == ttnn.float32:
            def up_split(w_f32: torch.Tensor):
                w_c = w_f32.detach().float().contiguous()
                hi = w_c.to(torch.bfloat16)
                lo = (w_c - hi.float()).to(torch.bfloat16)
                return (
                    ttnn.from_torch(hi, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
                    ttnn.from_torch(lo, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
                )

            ca_f = (glue.ca_linear[1].weight.float() * glue.ca_linear[0].weight.float()[None, :]).t()
            ll_f = (glue.local_latents_linear[1].weight.float()
                    * glue.local_latents_linear[0].weight.float()[None, :]).t()
            self._ca_ll_hi, self._ca_ll_lo = up_split(torch.cat([ca_f, ll_f], dim=1))
            if self.sequence_readout_enabled:
                seq_f = (glue.sequence_readout[1].weight.float()
                         * glue.sequence_readout[0].weight.float()[None, :]).t()
                self._seq_hi, self._seq_lo = up_split(seq_f)

    def deallocate(self) -> None:
        """Free all device weight tensors held by this module."""
        for attr in ("ca_norm_w", "ca_w", "ll_norm_w", "ll_w",
                     "seq_norm_w", "seq_w", "ins_q_w", "ins_k_w",
                     "_ca_ll_hi", "_ca_ll_lo", "_seq_hi", "_seq_lo"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)
        zc = getattr(self, "_zero_ins_cache", None)
        if zc:
            for t in zc.values():
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
            zc.clear()

    def _upload_masks(self, batch: dict, n_pad: int, *, need_seq: bool = True) -> tuple:
        from tt_bio._vendor.rfd4_prep._cif.model_masks import compute_flow_emit_masks

        emit = compute_flow_emit_masks(batch)
        multi = getattr(self.device, "get_num_devices", lambda: 1)() > 1
        mm = ttnn.ShardTensorToMesh(self.device, dim=0) if multi else None
        want_seq = bool(need_seq and self.sequence_readout_enabled)

        # Pack 2 or 3 [B, n_pad, 1] masks along the tile-aligned token axis (dim=1)
        # so multi-chip SPMD pays 1 host->device transfer instead of 3.
        arrs = [
            _pad_1d(_as_np(emit["bb_ca"]).astype(np.float32), n_pad, 0.0),
            _pad_1d(_as_np(emit["local_latents"]).astype(np.float32), n_pad, 0.0),
        ]
        if want_seq:
            arrs.append(_pad_1d(_as_np(batch["padding_mask"]).astype(np.float32), n_pad, 0.0))

        if multi and n_pad % 32 == 0:
            packed = np.concatenate(arrs, axis=1)[..., None]  # [B, k*n_pad, 1]
            t_rm = ttnn.from_torch(
                torch.from_numpy(np.ascontiguousarray(packed)),
                dtype=self.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device,
                mesh_mapper=mm,
            )
            t_tile = ttnn.to_layout(t_rm, ttnn.TILE_LAYOUT)
            if t_tile is not t_rm:
                ttnn.deallocate(t_rm)
            b_local = int(t_tile.shape[0])
            emit_ca = ttnn.slice(t_tile, [0, 0, 0], [b_local, n_pad, 1])
            emit_ll = ttnn.slice(t_tile, [0, n_pad, 0], [b_local, 2 * n_pad, 1])
            pad_m = ttnn.slice(t_tile, [0, 2 * n_pad, 0], [b_local, 3 * n_pad, 1]) if want_seq else None
            ttnn.deallocate(t_tile)
            return emit_ca, emit_ll, pad_m

        def up_m(m: np.ndarray) -> object:
            t = torch.from_numpy(m[..., None].copy())
            return ttnn.from_torch(
                t, dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                **({"mesh_mapper": mm} if mm is not None else {}))

        emit_ca = up_m(arrs[0])
        emit_ll = up_m(arrs[1])
        pad_m = up_m(arrs[2]) if want_seq else None
        return emit_ca, emit_ll, pad_m

    def __call__(self, s, batch: dict, *, insertion: bool = True, sequence: bool = True,
                 masks_dev: tuple | None = None) -> dict[str, dict[str, object]]:
        """Run the heads on device tensor ``s`` ([b, n_pad, 768]).

        Returns the same nested dict schema as :meth:`FlowGlue.heads` with
        device tensors (``ttnn.Tensor`` untaped, ``ag.Tensor`` taped).
        """
        s_raw = getattr(s, "value", s)
        n_pad = int(s_raw.shape[1])
        run_seq = bool(sequence and self.sequence_readout_enabled)
        if masks_dev is None:
            emit_ca, emit_ll, pad_m = self._upload_masks(batch, n_pad, need_seq=run_seq)
        else:
            emit_ca, emit_ll, pad_m = masks_dev

        s32 = s if s_raw.dtype == self.dtype else ttnn.typecast(s, self.dtype)
        param = self.cfg["output_parameterization"]

        # 1. bb_ca: RMSNorm(768) -> Linear(768, 3) -> * emit_ca
        ca_h = ttnn.rms_norm(
            s32, weight=self.ca_norm_w, epsilon=EPS, compute_kernel_config=self.ckc)
        ca_v = _split2_mm(ca_h, self.ca_w, self.dtype, self.ckc)
        bb_ca = ttnn.multiply(ca_v, emit_ca)

        # 2. local_latents: RMSNorm(768) -> Linear(768, 32) -> * emit_ll
        ll_h = ttnn.rms_norm(
            s32, weight=self.ll_norm_w, epsilon=EPS, compute_kernel_config=self.ckc)
        ll_v = _split2_mm(ll_h, self.ll_w, self.dtype, self.ckc)
        local_latents = ttnn.multiply(ll_v, emit_ll)

        out: dict[str, dict[str, object]] = {
            "bb_ca": {param["bb_ca"]: bb_ca},
            "local_latents": {param["local_latents"]: local_latents},
        }

        s32_det = ops.wrap_untaped(getattr(s32, "value", s32)) if ops.taping() else s32

        # 3. sequence_readout: RMSNorm(768) -> Linear(768, 147) -> * padding_mask
        # Detached from `s` by default (`sequence_readout.detach=True`), matching upstream so
        # auxiliary sequence supervision updates the readout head without perturbing the trunk.
        if run_seq:
            seq_s = s32_det if getattr(self, "sequence_readout_detach", True) else s32
            seq_h = ttnn.rms_norm(
                seq_s, weight=self.seq_norm_w, epsilon=EPS, compute_kernel_config=self.ckc)
            seq_v = _split2_mm(seq_h, self.seq_w, self.dtype, self.ckc)
            out["sequence"] = {"logits": ttnn.multiply(seq_v, pad_m)}

        # 4. insertion: q = s @ Wq, k = s @ Wk, logits = (q @ k^T) * (768 ** -0.5)
        # Always detached from `s`, matching upstream `insertion_seqs = s.detach()`.
        if insertion:
            q = _split2_mm(s32_det, self.ins_q_w, self.dtype, self.ckc)
            k = _split2_mm(s32_det, self.ins_k_w, self.dtype, self.ckc)
            ins_raw = _split2_mm(q, k, self.dtype, self.ckc, transpose_b=True)
            out["insertion"] = {
                "logits": ttnn.multiply(ins_raw, self._insertion_head_scale)
            }

        # Free intermediates when untaped; under a tape, autograd owns their lifetime.
        if not ops.taping():
            for t in (ca_h, ca_v, ll_h, ll_v):
                ttnn.deallocate(t)
            if run_seq:
                ttnn.deallocate(seq_h)
                ttnn.deallocate(seq_v)
            if insertion:
                ttnn.deallocate(q)
                ttnn.deallocate(k)
                ttnn.deallocate(ins_raw)
            if masks_dev is None:
                ttnn.deallocate(emit_ca)
                ttnn.deallocate(emit_ll)
                if pad_m is not None:
                    ttnn.deallocate(pad_m)
            if s32 is not s:
                ttnn.deallocate(s32)

        return out

    def call_host(self, s, n: int, emit_ca: torch.Tensor, emit_ll: torch.Tensor,
                  pad_m: torch.Tensor | None, *, insertion: bool = True,
                  sequence: bool = True) -> dict[str, dict[str, torch.Tensor]]:
        """Untaped inference fast path returning masked host fp32 tensors directly.

        Folds the RMSNorm weights into pre-split bf16 (hi, lo) weight pairs so non-final steps
        execute one RMSNorm, one packed [bb_ca | local_latents] matmul, and one PCIe download.
        """
        from ..tenstorrent import download

        run_seq = bool(sequence and self.sequence_readout_enabled and self._seq_hi is not None)
        s32 = s if s.dtype == self.dtype else ttnn.typecast(s, self.dtype)
        s_rms = ttnn.rms_norm(s32, epsilon=EPS, compute_kernel_config=self.ckc)
        a_hi = ttnn.typecast(s_rms, ttnn.bfloat16)
        a_hi32 = ttnn.typecast(a_hi, ttnn.float32)
        a_lo32 = ttnn.subtract(s_rms, a_hi32)
        ttnn.deallocate(a_hi32)
        a_lo = ttnn.typecast(a_lo32, ttnn.bfloat16)
        ttnn.deallocate(a_lo32)
        ttnn.deallocate(s_rms)

        ca_ll_dev = _split2_mm_pre(a_hi, a_lo, self._ca_ll_hi, self._ca_ll_lo, self.dtype, self.ckc)
        seq_dev = (_split2_mm_pre(a_hi, a_lo, self._seq_hi, self._seq_lo, self.dtype, self.ckc)
                   if run_seq else None)
        ttnn.deallocate(a_hi)
        ttnn.deallocate(a_lo)

        ins_dev = None
        if insertion:
            q = _split2_mm(s32, self.ins_q_w, self.dtype, self.ckc)
            k = _split2_mm(s32, self.ins_k_w, self.dtype, self.ckc)
            ins_dev = _split2_mm(q, k, self.dtype, self.ckc, transpose_b=True)
            ttnn.deallocate(q)
            ttnn.deallocate(k)

        if s32 is not s:
            ttnn.deallocate(s32)

        param = self.cfg["output_parameterization"]
        ca_ll = download(ca_ll_dev)
        ttnn.deallocate(ca_ll_dev)
        host: dict[str, dict[str, torch.Tensor]] = {
            "bb_ca": {param["bb_ca"]: ca_ll[:, :n, :3] * emit_ca},
            "local_latents": {param["local_latents"]: ca_ll[:, :n, 3:3 + self._ll_dim] * emit_ll},
        }
        if seq_dev is not None:
            seq = download(seq_dev)
            ttnn.deallocate(seq_dev)
            host["sequence"] = {"logits": seq[:, :n] * pad_m}
        if ins_dev is not None:
            ins = download(ins_dev)
            ttnn.deallocate(ins_dev)
            host["insertion"] = {"logits": ins[:, :n, :n] * self._insertion_head_scale}
        return host
