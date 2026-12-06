"""On-device Blackhole MeshDevice loss and gradient-seed evaluation for RFD4 heads.

Eliminates the large D2H readbacks (``ca_t``, ``ll_t``, ``seq_t``, ``ins_t``) and
H2D seed uploads (``d_ca_tt``, ``d_ll_tt``, ``d_seq_tt``, ``dz_ins``) in
:func:`tt_bio.train.rfd4_heads.device_winner_loss_spmd`, keeping all four head
outputs and their gradient seeds resident on the MeshDevice in fp32 ``TILE_LAYOUT``
and returning only a tiny ``[b_local, 1, 4]`` per-example scalar loss tensor.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import ttnn

from . import rfd4_objective as RO
from .mesh_dp import mesh_world, put_sharded, read_sharded

__all__ = [
    "can_use_device_heads_loss",
    "prepare_heads_loss_host_tensors",
    "compute_heads_loss_and_seeds_device",
    "device_insertion_loss_on_device",
]

_ARANGE_CACHE: dict[tuple[int, int], Any] = {}
_ONES_COL_CACHE: dict[tuple[int, int], Any] = {}


def _get_ones_col_dev(dev, n_cols: int):
    """Persistent replicated 2D ``[n_cols, 1]`` fp32 TILE ones for exact 2-part fp32 reduction."""
    key = (id(dev), int(n_cols))
    t = _ONES_COL_CACHE.get(key)
    if t is None or (hasattr(t, "is_allocated") and not t.is_allocated()):
        arr = torch.ones((n_cols, 1), dtype=torch.float32)
        t = ttnn.from_torch(arr, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        _ONES_COL_CACHE[key] = t
    return t


def _sum_last_f32(x_tt, dev, n_cols: int, ckc):
    """Exact IEEE fp32 reduction along dim=-1 via 2-part bf16-residual HiFi4 matmul (~1e-7 rel)."""
    ones_c = _get_ones_col_dev(dev, n_cols)
    x_bf = ttnn.typecast(x_tt, ttnn.bfloat16)
    x_hi = ttnn.typecast(x_bf, ttnn.float32)
    ttnn.deallocate(x_bf)
    x_lo = ttnn.subtract(x_tt, x_hi)
    s_hi = ttnn.matmul(x_hi, ones_c, dtype=ttnn.float32, compute_kernel_config=ckc)
    ttnn.deallocate(x_hi)
    s_lo = ttnn.matmul(x_lo, ones_c, dtype=ttnn.float32, compute_kernel_config=ckc)
    ttnn.deallocate(x_lo)
    out = ttnn.add(s_hi, s_lo)
    ttnn.deallocate(s_hi)
    ttnn.deallocate(s_lo)
    return out


def _as_torch(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu() if x.device.type != "cpu" else x.detach()
    return torch.as_tensor(x)


def can_use_device_heads_loss(dev) -> bool:
    """True when ``ttnn`` and ``dev`` support on-device fp32 loss + seed ops (false on CPU mocks)."""
    if dev is None:
        return False
    for fn in ("eq", "exp", "log", "max", "min", "matmul", "reciprocal", "subtract", "multiply", "add", "slice", "concat"):
        if not hasattr(ttnn, fn):
            return False
    # Mock devices in CPU unit tests do not expose a real MeshDevice/Device buffer_address/id.
    mod = type(dev).__module__
    if mod.startswith("tests.") or mod == "builtins":
        return False
    return True


def _get_arange_dev(dev, n_cols: int):
    """Return a persistent replicated ``[1, 1, n_cols]`` fp32 TILE tensor ``0..n_cols-1``."""
    key = (id(dev), int(n_cols))
    t = _ARANGE_CACHE.get(key)
    if t is None or (hasattr(t, "is_allocated") and not t.is_allocated()):
        arr = torch.arange(n_cols, dtype=torch.float32).reshape(1, 1, n_cols)
        t = ttnn.from_torch(arr, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        _ARANGE_CACHE[key] = t
    return t


def _pad_tok(t: torch.Tensor, n_pad: int) -> torch.Tensor:
    """Zero-pad ``dim=1`` of a ``[B, n_tok, ...]`` tensor to ``n_pad``."""
    n_tok = int(t.shape[1])
    if n_tok == n_pad:
        return t
    out = torch.zeros((t.shape[0], n_pad, *t.shape[2:]), dtype=t.dtype)
    out[:, :n_tok] = t
    return out


def prepare_heads_loss_host_tensors(
    batch: dict,
    n_pad: int,
    *,
    run_seq: bool,
    weights: dict[str, float],
    grad_scale: float = 1.0,
    fused_pack: bool = False,
    d_ca: int = 3,
    d_ll: int = 32,
) -> dict[str, Any]:
    """Precompute compact fp32 host tensors for on-device heads loss + seed evaluation.

    All scalar arithmetic is done in float64 before casting to float32 so masks,
    inverse-variance time weights ``tw``, and token counts ``nres`` match
    :func:`RO.terms` to fp32 precision.

    When ``fused_pack=True``, packs ``dx_ca``, ``dx_ll``, and per-token scalar slots directly
    into a single ``[n_ex, n_pad, 64]`` fp32 ``packed_all`` buffer for
    ``heads_fm_seq_loss_grad`` (eliminating intermediate ``slots`` cat/transpose/copy buffers).
    """
    pad = _as_torch(batch["padding_mask"]).to(torch.bool)
    n_ex, n_tok = int(pad.shape[0]), int(pad.shape[1])
    in_ctx = _as_torch(batch["is_in_context_conditioning"]).to(torch.bool)
    emit_bb = pad & ~in_ctx
    emit_ll = emit_bb & _as_torch(batch["supports_local_latent"]).to(torch.bool)
    res = _as_torch(batch["is_resolved_mask"]).to(torch.bool)
    sup_bb = emit_bb & res
    sup_ll = emit_ll & res
    lw_raw = batch.get("loss_weight")
    lw_f64 = None if lw_raw is None else _as_torch(lw_raw).to(torch.float64)

    wt_ca = float(weights.get("bb_ca", 1.0))
    wt_ll = float(weights.get("local_latents", 1.0))
    wt_seq = float(weights.get("sequence_prediction", 1.0))
    wt_ins = float(weights.get("insertion_prediction", 1.0))

    g_norm = float(grad_scale)

    def _prep_fm_unpadded(x1_raw, xt_raw, t_raw, sup, wt: float):
        t1 = _as_torch(t_raw).to(torch.float64)
        one_m_t_1d = 1.0 - t1
        s = sup.to(torch.float64)
        w = s if lw_f64 is None else (lw_f64 * s)
        nres = sup.sum(-1).clamp_min(1).to(torch.float64)
        tw = 1.0 / (one_m_t_1d * one_m_t_1d + RO._T_EPS)
        # alpha[b, n] = w[b, n] * tw[b] / nres[b]  (0 outside sup)
        alpha = w * (tw / nres)[:, None]
        one_m_t_bn = one_m_t_1d[:, None].expand(n_ex, n_tok)
        grad_scale_bn = alpha * (-2.0 * wt * g_norm) * one_m_t_bn
        x1 = _as_torch(x1_raw).to(torch.float32)
        xt = _as_torch(xt_raw).to(torch.float32)
        dx = (x1 - xt) * sup.unsqueeze(-1)
        return (
            dx,
            one_m_t_bn.to(torch.float32),
            alpha.to(torch.float32),
            grad_scale_bn.to(torch.float32),
        )

    dx_ca_raw, omt_ca_raw, alpha_ca_raw, gscale_ca_raw = _prep_fm_unpadded(
        batch["x_1"]["bb_ca"], batch["x_t"]["bb_ca"], batch["t"]["bb_ca"], sup_bb, wt_ca,
    )
    dx_ll_raw, omt_ll_raw, alpha_ll_raw, gscale_ll_raw = _prep_fm_unpadded(
        batch["x_1"]["local_latents"], batch["x_t"]["local_latents"], batch["t"]["local_latents"], sup_ll, wt_ll,
    )

    if fused_pack:
        packed_all = torch.zeros((n_ex, n_pad, 64), dtype=torch.float32)
        packed_all[:, :n_tok, 0:d_ca] = dx_ca_raw
        packed_all[:, :n_tok, 3] = omt_ca_raw
        packed_all[:, :n_tok, 4] = alpha_ca_raw
        packed_all[:, :n_tok, 5] = gscale_ca_raw
        packed_all[:, :n_tok, 6] = omt_ll_raw
        packed_all[:, :n_tok, 7] = alpha_ll_raw
        packed_all[:, :n_tok, 8] = gscale_ll_raw
        packed_all[:, :n_tok, 32:32 + d_ll] = dx_ll_raw

        if run_seq:
            target = _as_torch(batch["residue_type"]).to(torch.int64)
            seq_cond = batch.get("condition_sequence_1_residue")
            lm = sup_ll if seq_cond is None else (sup_ll & (_as_torch(seq_cond) == RO.SEQ_MASK_TOKEN))
            safe = torch.where(lm, target, torch.zeros_like(target))
            nv = lm.sum(-1)
            snv = nv.clamp_min(1).to(torch.float64)
            t_ll = _as_torch(batch["t"]["local_latents"]).to(torch.float64)
            active = ((t_ll >= 0.0) & (t_ll <= 1.0) & (nv > 0)).to(torch.float64)
            seq_scale_loss = lm.to(torch.float64) * (active / snv)[:, None]
            seq_scale_grad = seq_scale_loss * (wt_seq * g_norm)
            packed_all[:, :n_tok, 9] = safe.to(torch.float32)
            packed_all[:, :n_tok, 10] = seq_scale_loss.to(torch.float32)
            packed_all[:, :n_tok, 11] = seq_scale_grad.to(torch.float32)

        target_ins = _as_torch(batch["insertion_source_idx"]).to(torch.int64)
        row_ins = target_ins >= 0
        had_ins = bool(row_ins.any().item())
        ins_key_ok = None
        ins_packed = None
        if had_ins:
            key_ok = pad & (target_ins < 0)
            safe_ins = torch.where(row_ins, target_ins, torch.zeros_like(target_ins))
            nv_ins = row_ins.sum(-1).to(torch.float64)
            snv_ins = nv_ins.clamp_min(1.0)
            has_ins = row_ins.any(-1).to(torch.float64)
            ins_scale_loss = row_ins.to(torch.float64) * (has_ins / snv_ins)[:, None]
            ins_scale_grad = ins_scale_loss * (wt_ins * g_norm)
            ins_packed = torch.zeros((n_ex, 3 * n_pad, 1), dtype=torch.float32)
            ins_packed[:, :n_tok, 0] = safe_ins.to(torch.float32)
            ins_packed[:, n_pad:n_pad + n_tok, 0] = ins_scale_loss.to(torch.float32)
            ins_packed[:, 2 * n_pad:2 * n_pad + n_tok, 0] = ins_scale_grad.to(torch.float32)
            ins_key_ok = _pad_tok(key_ok.to(torch.float32), n_pad).unsqueeze(1).contiguous()

        return {
            "packed_all": packed_all,
            "ins_packed": ins_packed,
            "had_ins": had_ins,
            "ins_key_ok": ins_key_ok,
            "wt_ca": wt_ca,
            "wt_ll": wt_ll,
            "wt_seq": wt_seq,
            "wt_ins": wt_ins,
            "sup_bb": sup_bb,
            "emit_bb": emit_bb,
            "lw_f64": lw_f64,
        }

    dx_ca = _pad_tok(dx_ca_raw, n_pad).contiguous()
    dx_ll = _pad_tok(dx_ll_raw, n_pad).contiguous()
    slots: list[torch.Tensor] = [
        _pad_tok(omt_ca_raw, n_pad), _pad_tok(alpha_ca_raw, n_pad), _pad_tok(gscale_ca_raw, n_pad),
        _pad_tok(omt_ll_raw, n_pad), _pad_tok(alpha_ll_raw, n_pad), _pad_tok(gscale_ll_raw, n_pad),
    ]

    if run_seq:
        target = _as_torch(batch["residue_type"]).to(torch.int64)
        seq_cond = batch.get("condition_sequence_1_residue")
        lm = sup_ll if seq_cond is None else (sup_ll & (_as_torch(seq_cond) == RO.SEQ_MASK_TOKEN))
        safe = torch.where(lm, target, torch.zeros_like(target))
        nv = lm.sum(-1)
        snv = nv.clamp_min(1).to(torch.float64)
        t_ll = _as_torch(batch["t"]["local_latents"]).to(torch.float64)
        active = ((t_ll >= 0.0) & (t_ll <= 1.0) & (nv > 0)).to(torch.float64)
        seq_scale_loss = lm.to(torch.float64) * (active / snv)[:, None]
        seq_scale_grad = seq_scale_loss * (wt_seq * g_norm)
        slots.extend([
            _pad_tok(safe.to(torch.float32), n_pad),
            _pad_tok(seq_scale_loss.to(torch.float32), n_pad),
            _pad_tok(seq_scale_grad.to(torch.float32), n_pad),
        ])

    target_ins = _as_torch(batch["insertion_source_idx"]).to(torch.int64)
    row_ins = target_ins >= 0
    had_ins = bool(row_ins.any().item())
    ins_key_ok = None
    if had_ins:
        key_ok = pad & (target_ins < 0)
        safe_ins = torch.where(row_ins, target_ins, torch.zeros_like(target_ins))
        nv_ins = row_ins.sum(-1).to(torch.float64)
        snv_ins = nv_ins.clamp_min(1.0)
        has_ins = row_ins.any(-1).to(torch.float64)
        ins_scale_loss = row_ins.to(torch.float64) * (has_ins / snv_ins)[:, None]
        ins_scale_grad = ins_scale_loss * (wt_ins * g_norm)
        slots.extend([
            _pad_tok(safe_ins.to(torch.float32), n_pad),
            _pad_tok(ins_scale_loss.to(torch.float32), n_pad),
            _pad_tok(ins_scale_grad.to(torch.float32), n_pad),
        ])
        ins_key_ok_2d = _pad_tok(key_ok.to(torch.float32), n_pad)  # [n_ex, n_pad]
        ins_key_ok = ins_key_ok_2d.unsqueeze(1).contiguous()       # [n_ex, 1, n_pad]

    # Pack all [n_ex, n_pad] scalar masks along tile-aligned dim=1 -> 1 single H2D transfer.
    packed_tok = torch.cat(slots, dim=1).unsqueeze(-1).contiguous()  # [n_ex, K*n_pad, 1]
    return {
        "dx_ca": dx_ca,
        "dx_ll": dx_ll,
        "packed_tok": packed_tok,
        "n_slots": len(slots),
        "had_ins": had_ins,
        "ins_key_ok": ins_key_ok,
        "wt_ca": wt_ca,
        "wt_ll": wt_ll,
        "wt_seq": wt_seq,
        "wt_ins": wt_ins,
        "sup_bb": sup_bb,
        "emit_bb": emit_bb,
        "lw_f64": lw_f64,
    }


def _f32_sum_ckc(dev):
    arch = dev.arch() if hasattr(dev, "arch") else ttnn.ARCH.BLACKHOLE
    return ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _ce_loss_and_grad_device(
    z_tt,
    target_tok_tt,
    scale_loss_tt,
    scale_grad_tt,
    dev,
    n_cols: int,
    *,
    key_ok_tt=None,
    ckc=None,
):
    """Exact fp32 cross-entropy per-example loss ``[b_local, 1, 1]`` and grad seed on device.

    Uses ``log_se - z_shift[target]`` (overflow/underflow-proof) with one-hot built on
    device via ``ttnn.eq(target, arange(n_cols))`` so zero ``[B, N, C]`` tensors cross PCIe.
    """
    if ckc is None:
        ckc = _f32_sum_ckc(dev)
    if key_ok_tt is not None:
        # zm = z * key_ok + (key_ok - 1.0) * 1e9  (0 when key_ok=1, -1e9 when key_ok=0)
        z_masked = ttnn.multiply(z_tt, key_ok_tt)
        km1 = ttnn.subtract(key_ok_tt, 1.0)
        neg_bias = ttnn.multiply(km1, 1e9)
        ttnn.deallocate(km1)
        zm = ttnn.add(z_masked, neg_bias)
        ttnn.deallocate(z_masked)
        ttnn.deallocate(neg_bias)
    else:
        zm = z_tt

    m = ttnn.max(zm, dim=-1, keepdim=True)
    z_shift = ttnn.subtract(zm, m)
    ttnn.deallocate(m)
    if key_ok_tt is not None:
        ttnn.deallocate(zm)

    ez = ttnn.exp(z_shift, fast_and_approximate_mode=False)
    se = _sum_last_f32(ez, dev, n_cols, ckc)
    log_se = ttnn.log(se)
    inv_se = ttnn.reciprocal(se)
    ttnn.deallocate(se)
    p = ttnn.multiply(ez, inv_se)
    ttnn.deallocate(ez)
    ttnn.deallocate(inv_se)

    arange_c = _get_arange_dev(dev, n_cols)
    onehot = ttnn.eq(target_tok_tt, arange_c)
    if onehot.dtype != ttnn.float32:
        onehot_f = ttnn.typecast(onehot, ttnn.float32)
        ttnn.deallocate(onehot)
        onehot = onehot_f

    z_tgt_prod = ttnn.multiply(z_shift, onehot)
    ttnn.deallocate(z_shift)
    z_tgt = _sum_last_f32(z_tgt_prod, dev, n_cols, ckc)
    ttnn.deallocate(z_tgt_prod)

    ce_tok = ttnn.subtract(log_se, z_tgt)
    ttnn.deallocate(log_se)
    ttnn.deallocate(z_tgt)

    ce_w = ttnn.multiply(ce_tok, scale_loss_tt)
    ttnn.deallocate(ce_tok)

    diff = ttnn.subtract(p, onehot)
    ttnn.deallocate(p)
    ttnn.deallocate(onehot)
    dz = ttnn.multiply(diff, scale_grad_tt)
    ttnn.deallocate(diff)
    if key_ok_tt is not None:
        dz_m = ttnn.multiply(dz, key_ok_tt)
        ttnn.deallocate(dz)
        dz = dz_m
    return ce_w, dz


def compute_heads_loss_and_seeds_device(
    ca_t,
    ll_t,
    seq_t,
    ins_t,
    stacked_bw: dict,
    *,
    weights: dict[str, float],
    signed_volume_weight: float = 0.0,
    grad_scale: float = 1.0,
) -> dict[str, Any]:
    """Compute all RFD4 head losses and fp32 gradient seeds strictly on the MeshDevice.

    Returns a dict containing:
      - ``loss_packed_tt``: ``[b_local, 1, K]`` fp32 TILE tensor of per-example unweighted
        losses (read back via a single tiny ``read_sharded`` after bwd enqueue).
      - ``loss_cols``: ordered list of term names matching columns of ``loss_packed_tt``.
      - ``d_ca_tt``, ``d_ll_tt``, ``d_seq_tt`` (or None), ``dz_ins`` (or None): device seeds.
      - ``had_ins``: bool, ``have_seq_seed``: bool.
      - ``sv_loss_np``: ``np.ndarray`` or None (only when ``signed_volume_weight > 0.0``).
    """
    ca_raw = getattr(ca_t, "value", ca_t)
    ll_raw = getattr(ll_t, "value", ll_t)
    seq_raw = getattr(seq_t, "value", seq_t) if seq_t is not None else None
    ins_raw = getattr(ins_t, "value", ins_t) if ins_t is not None else None
    b_local, n_pad = int(ca_raw.shape[0]), int(ca_raw.shape[1])
    dev = ca_raw.device()
    run_seq = seq_raw is not None

    from ..rfd4 import nontrunk_fused as _ntf
    d_ca = int(ca_raw.shape[-1])
    d_ll = int(ll_raw.shape[-1])
    use_fused_heads = (
        _ntf.HEADS_LOSS_FUSED
        and _ntf.is_real_device(dev)
        and (n_pad % 32 == 0)
        and 0 < d_ca <= 3
        and 0 < d_ll <= 32
        and ca_raw.dtype == ttnn.float32
        and ll_raw.dtype == ttnn.float32
        and (
            not run_seq
            or (
                seq_raw.dtype == ttnn.float32
                and 0 < int(seq_raw.shape[-1]) <= 512
            )
        )
    )

    prep = prepare_heads_loss_host_tensors(
        stacked_bw, n_pad, run_seq=run_seq, weights=weights,
        grad_scale=grad_scale, fused_pack=use_fused_heads, d_ca=d_ca, d_ll=d_ll,
    )
    had_ins = bool(prep["had_ins"] and ins_raw is not None)

    if use_fused_heads:
        packed_all_dev = put_sharded(
            prep["packed_all"], dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
        )
        loss_packed_tt, d_ca_tt, d_ll_tt, d_seq_tt = _ntf.heads_fm_seq_loss_grad(
            ca_raw, ll_raw, packed_all_dev, seq_raw if run_seq else None,
        )
        ttnn.deallocate(packed_all_dev)

        loss_cols = ["bb_ca", "local_latents"]
        have_seq_seed = bool(run_seq)
        if run_seq:
            loss_cols.append("sequence_prediction")

        dz_ins = None
        if had_ins:
            ins_packed_dev = put_sharded(prep["ins_packed"], dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            ins_key_ok_dev = put_sharded(prep["ins_key_ok"], dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            ins_tgt = ttnn.slice(ins_packed_dev, [0, 0, 0], [b_local, n_pad, 1])
            ins_sl = ttnn.slice(ins_packed_dev, [0, n_pad, 0], [b_local, 2 * n_pad, 1])
            ins_sg = ttnn.slice(ins_packed_dev, [0, 2 * n_pad, 0], [b_local, 3 * n_pad, 1])
            ttnn.deallocate(ins_packed_dev)
            loss_ins_b, dz_ins = _ce_loss_and_grad_device(
                ins_raw, ins_tgt, ins_sl, ins_sg, dev, n_pad, key_ok_tt=ins_key_ok_dev,
            )
            ttnn.deallocate(ins_tgt)
            ttnn.deallocate(ins_sl)
            ttnn.deallocate(ins_sg)
            ttnn.deallocate(ins_key_ok_dev)
            joined = ttnn.concat([loss_packed_tt, loss_ins_b], dim=1)
            ttnn.deallocate(loss_packed_tt)
            ttnn.deallocate(loss_ins_b)
            loss_packed_tt = joined
            loss_cols.append("insertion_prediction")
    else:
        packed_dev = put_sharded(prep["packed_tok"], dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        dx_ca_dev = put_sharded(prep["dx_ca"], dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        dx_ll_dev = put_sharded(prep["dx_ll"], dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ins_key_ok_dev = (
            put_sharded(prep["ins_key_ok"], dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            if had_ins else None
        )

        def _slot(idx: int):
            return ttnn.slice(packed_dev, [0, idx * n_pad, 0], [b_local, (idx + 1) * n_pad, 1])

        ckc = _f32_sum_ckc(dev)

        def _fm_on_dev(v_raw, dx_dev, s0: int):
            omt = _slot(s0)
            alpha = _slot(s0 + 1)
            gscale = _slot(s0 + 2)
            scaled_v = ttnn.multiply(v_raw, omt)
            ttnn.deallocate(omt)
            err = ttnn.subtract(dx_dev, scaled_v)
            ttnn.deallocate(scaled_v)
            ttnn.deallocate(dx_dev)
            err2 = ttnn.multiply(err, err)
            w_err2 = ttnn.multiply(err2, alpha)
            ttnn.deallocate(err2)
            ttnn.deallocate(alpha)
            s_d = _sum_last_f32(w_err2, dev, int(v_raw.shape[-1]), ckc)
            ttnn.deallocate(w_err2)
            dv = ttnn.multiply(err, gscale)
            ttnn.deallocate(err)
            ttnn.deallocate(gscale)
            return s_d, dv

        loss_ca_b, d_ca_tt = _fm_on_dev(ca_raw, dx_ca_dev, 0)
        loss_ll_b, d_ll_tt = _fm_on_dev(ll_raw, dx_ll_dev, 3)

        loss_parts = [loss_ca_b, loss_ll_b]
        loss_cols = ["bb_ca", "local_latents"]
        next_slot = 6

        d_seq_tt = None
        have_seq_seed = False
        if run_seq:
            seq_tgt = _slot(next_slot)
            seq_sl = _slot(next_slot + 1)
            seq_sg = _slot(next_slot + 2)
            next_slot += 3
            n_cls = int(seq_raw.shape[-1])
            loss_seq_b, d_seq_tt = _ce_loss_and_grad_device(
                seq_raw, seq_tgt, seq_sl, seq_sg, dev, n_cls,
            )
            ttnn.deallocate(seq_tgt)
            ttnn.deallocate(seq_sl)
            ttnn.deallocate(seq_sg)
            loss_parts.append(loss_seq_b)
            loss_cols.append("sequence_prediction")
            have_seq_seed = True

        dz_ins = None
        if had_ins:
            ins_tgt = _slot(next_slot)
            ins_sl = _slot(next_slot + 1)
            ins_sg = _slot(next_slot + 2)
            loss_ins_b, dz_ins = _ce_loss_and_grad_device(
                ins_raw, ins_tgt, ins_sl, ins_sg, dev, n_pad, key_ok_tt=ins_key_ok_dev,
            )
            ttnn.deallocate(ins_tgt)
            ttnn.deallocate(ins_sl)
            ttnn.deallocate(ins_sg)
            ttnn.deallocate(ins_key_ok_dev)
            loss_parts.append(loss_ins_b)
            loss_cols.append("insertion_prediction")

        ttnn.deallocate(packed_dev)
        loss_packed_tt = ttnn.concat(loss_parts, dim=1)
        for lp in loss_parts:
            ttnn.deallocate(lp)

    # Optional signed_volume_weight > 0.0 (only reads tiny [n_ex, n_tok, 3] ca_t when valid tet exist).
    sv_loss_np = None
    if signed_volume_weight > 0.0:
        n_tok = int(stacked_bw["padding_mask"].shape[1])
        n_ex = int(stacked_bw["padding_mask"].shape[0])
        sup_bb = prep["sup_bb"]
        lw_f64 = prep["lw_f64"]
        sup_sv = sup_bb if lw_f64 is None else (sup_bb & (lw_f64 > 0.0))
        tet_t = _as_torch(stacked_bw["tetrahedral_vertices"]).to(torch.int64)
        if not bool(((tet_t[..., 0] >= 0) & sup_sv).any().item()):
            sv_loss_np = np.zeros(n_ex, dtype=np.float64)
        else:
            ca_cpu = read_sharded(ca_raw, dev)[:, :n_tok, :3].to(torch.float64)
            t_ca = _as_torch(stacked_bw["t"]["bb_ca"]).to(torch.float64)[:, None, None]
            e_ca = prep["emit_bb"].unsqueeze(-1).to(torch.float64)
            pred = (_as_torch(stacked_bw["x_t"]["bb_ca"]).to(torch.float64) + (1.0 - t_ca) * ca_cpu) * e_ca
            sv_l, dp = RO.signed_volume_loss(
                pred,
                _as_torch(stacked_bw["x_1"]["bb_ca"]),
                tet_t,
                sup_sv,
            )
            sv_loss_np = np.asarray(sv_l, dtype=np.float64)
            if bool(np.any(dp)):
                dp_v = (
                    torch.from_numpy(np.ascontiguousarray(dp, dtype=np.float64))
                    * (float(signed_volume_weight) * float(grad_scale) * (1.0 - t_ca) * e_ca)
                ).to(torch.float32)
                dp_pad = _pad_tok(dp_v, n_pad).contiguous()
                dp_tt = put_sharded(dp_pad, dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                d_ca_new = ttnn.add(d_ca_tt, dp_tt)
                ttnn.deallocate(d_ca_tt)
                ttnn.deallocate(dp_tt)
                d_ca_tt = d_ca_new

    return {
        "loss_packed_tt": loss_packed_tt,
        "loss_cols": loss_cols,
        "d_ca_tt": d_ca_tt,
        "d_ll_tt": d_ll_tt,
        "d_seq_tt": d_seq_tt,
        "dz_ins": dz_ins,
        "had_ins": had_ins,
        "have_seq_seed": have_seq_seed,
        "sv_loss_np": sv_loss_np,
    }


def device_insertion_loss_on_device(
    z_tt,
    batch: dict,
    *,
    win: np.ndarray | None = None,
    weight: float = 1.0,
) -> tuple[np.ndarray, Any]:
    """On-device fp32 insertion cross-entropy loss + ``[b_local, n_pad, n_pad]`` grad seed."""
    b_local, n_pad, _ = (int(x) for x in z_tt.shape)
    dev = z_tt.device()
    world = mesh_world(dev)
    target_raw = _as_torch(batch["insertion_source_idx"]).to(torch.int64)
    pad_raw = _as_torch(batch["padding_mask"]).to(torch.bool)
    b, n_tok = int(target_raw.shape[0]), int(target_raw.shape[1])

    row = target_raw >= 0
    if not bool(row.any().item()):
        return np.zeros(b, dtype=np.float64), None

    if win is None:
        keep = torch.ones(b, dtype=torch.float64)
    else:
        keep = torch.zeros(b, dtype=torch.float64)
        keep[torch.as_tensor(win, dtype=torch.int64)] = 1.0 / len(win)

    key_ok = pad_raw & (target_raw < 0)
    safe = torch.where(row, target_raw, torch.zeros_like(target_raw))
    nv = row.sum(-1).to(torch.float64)
    snv = nv.clamp_min(1.0)
    has = row.any(-1).to(torch.float64)
    scale_loss = row.to(torch.float64) * (has / snv)[:, None]
    scale_grad = row.to(torch.float64) * (keep * float(weight) * has / snv)[:, None]

    packed = torch.cat([
        _pad_tok(safe.to(torch.float32), n_pad),
        _pad_tok(scale_loss.to(torch.float32), n_pad),
        _pad_tok(scale_grad.to(torch.float32), n_pad),
    ], dim=1).unsqueeze(-1).contiguous()
    key_ok_host = _pad_tok(key_ok.to(torch.float32), n_pad).unsqueeze(1).contiguous()

    packed_dev = put_sharded(packed, dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    key_ok_dev = put_sharded(key_ok_host, dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    tgt_dev = ttnn.slice(packed_dev, [0, 0, 0], [b_local, n_pad, 1])
    sl_dev = ttnn.slice(packed_dev, [0, n_pad, 0], [b_local, 2 * n_pad, 1])
    sg_dev = ttnn.slice(packed_dev, [0, 2 * n_pad, 0], [b_local, 3 * n_pad, 1])
    ttnn.deallocate(packed_dev)

    ce_w, dz = _ce_loss_and_grad_device(
        z_tt, tgt_dev, sl_dev, sg_dev, dev, n_pad, key_ok_tt=key_ok_dev,
    )
    ttnn.deallocate(tgt_dev)
    ttnn.deallocate(sl_dev)
    ttnn.deallocate(sg_dev)
    ttnn.deallocate(key_ok_dev)

    ce_t = read_sharded(ce_w, dev) if world > 1 else ttnn.to_torch(ce_w)
    ttnn.deallocate(ce_w)
    loss_np = ce_t.double().reshape(b, n_pad).sum(dim=1).numpy()
    return loss_np, dz
