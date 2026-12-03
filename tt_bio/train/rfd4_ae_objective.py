"""RFD4-Proteina autoencoder training objective, as upstream defines it, in float64 numpy on host.

Transcribed from NVIDIA/Baker-lab RFD4-Proteina (src/rfproteina/partial_autoencoder/autoencoder.py
and configs/training_ae.yaml / configs/releases/ae/2026_10_15_unified_biomolecule.yaml).
tests/test_rfd4_ae_objective.py validates every analytic gradient against central finite
differences in float64 (L1) with a deliberately broken arm that must fail.

Loss terms (sum of per-example means over the batch):
  - kl_w: Gaussian KL penalty on encoder (mean, log_scale) weighted by kl_weight (1e-4).
  - struct_l2 (or struct_l1 / struct_l12): all-atom coordinate reconstruction error
    over atom37_mask & loss_mask (nm), weighted by struct_weight (1.0) and optional
    blended_token_weights (balanced_fraction=0.25).
  - ce_seq: 147-class residue-type cross-entropy on seq_logits over loss_mask,
    weighted by seq_weight (1.0) and token_weights.
  - atom_presence_bce: binary cross-entropy with logits on atom_presence_logits over legal
    atom37 slots residue_atom_mask[residue_type] & loss_mask, weighted by
    atom_presence_weight (1.0) and token_weights.
"""

from __future__ import annotations

import numpy as np

from .objectives import Objective, register

__all__ = [
    "MUON_EXCLUDE",
    "UPDATE_RULE",
    "update_rule",
    "DEFAULT_WEIGHTS",
    "ae_masks",
    "ae_supervision_mask",
    "blended_token_weights",
    "kl_penalty",
    "struct_rec_loss",
    "seq_rec_loss",
    "atom_presence_loss",
    "rfd4_ae_loss",
]

#: Upstream configs/training_ae.yaml Muon exclusion patterns (kept on Adam).
MUON_EXCLUDE = (
    r"_factory\.",
    r"^encoder\.latent_decoder_mean_n_log_scale\.",
    r"^decoder\.(logit_linear|struct_linear|atom_presence_linear)\.",
)

#: Upstream configs/training_ae.yaml optimizer hyperparameters.
UPDATE_RULE = {
    "lr": 1e-4,
    "gradient_clip_val": 1.0,
    "muon_adjust_lr_fn": "match_rms_adamw",
    "muon_exclude_param_patterns": MUON_EXCLUDE,
    "balanced_fraction": 0.25,
    "kl_weight": 1e-4,
    "struct_type": "l2",
    "struct_weight": 1.0,
    "seq_weight": 1.0,
    "atom_presence_weight": 1.0,
}

DEFAULT_WEIGHTS = {
    "kl": 1e-4,
    "struct": 1.0,
    "seq": 1.0,
    "atom_presence": 1.0,
}


def update_rule(params, *, lr: float = 1e-4, **opt_kw):
    """Upstream RFD4 AE optimizer: Muon on 2-D weights outside MUON_EXCLUDE, Adam on the rest."""
    from .optim import AdamW, Muon
    return AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        clip_norm=UPDATE_RULE["gradient_clip_val"],
        muon=Muon(exclude=MUON_EXCLUDE, adjust_lr_fn="match_rms_adamw"),
        **opt_kw,
    )


def _residue_group_info() -> tuple[np.ndarray, int, int]:
    """Return (group_ids[147], atomize_idx, n_groups_plus_other) from vendored encoding."""
    from .._vendor.rfd4_prep._cif.encoding import (
        GLYCAN_NAMES,
        NCAA_NAMES,
        UNIFIED_ATOM37_ENCODING,
    )
    from .._vendor.atomworks.constants import STANDARD_AA, STANDARD_DNA, STANDARD_RNA

    groups = (
        tuple(STANDARD_AA),
        tuple(NCAA_NAMES),
        tuple(GLYCAN_NAMES),
        tuple(STANDARD_DNA),
        tuple(STANDARD_RNA),
    )
    ids = [
        next((i for i, names in enumerate(groups) if tok in names), len(groups))
        for tok in UNIFIED_ATOM37_ENCODING.tokens
    ]
    return (
        np.asarray(ids, dtype=np.int64),
        int(UNIFIED_ATOM37_ENCODING.token_to_idx["<A>"]),
        len(groups) + 1,
    )


def ae_masks(batch: dict) -> tuple[np.ndarray, np.ndarray]:
    """Upstream compute_ae_masks: (attention_mask, emit_mask) as bool arrays [B, N]."""
    pad = np.asarray(batch["padding_mask"], dtype=bool)
    ic = np.asarray(batch["is_in_context_conditioning"], dtype=bool)
    sll = np.asarray(batch["supports_local_latent"], dtype=bool)
    attend = pad & ~ic
    return attend, attend & sll


def ae_supervision_mask(batch: dict) -> np.ndarray:
    """Upstream compute_ae_supervision_mask: resolved local-latent tokens [B, N] bool."""
    _, emit = ae_masks(batch)
    return emit & np.asarray(batch["is_resolved_mask"], dtype=bool)


def blended_token_weights(
    residue_type: np.ndarray,
    mask: np.ndarray,
    balanced_fraction: float = 0.25,
    group_ids: np.ndarray | None = None,
    atomize_idx: int | None = None,
    n_groups: int | None = None,
) -> np.ndarray:
    """Upstream blended_token_weights in float64."""
    if not 0.0 <= balanced_fraction <= 1.0:
        raise ValueError("balanced_fraction must be between 0 and 1")
    rt = np.asarray(residue_type, dtype=np.int64)
    m = np.asarray(mask, dtype=bool)
    if group_ids is None or atomize_idx is None or n_groups is None:
        group_ids, atomize_idx, n_groups = _residue_group_info()
    res_mask = m & (rt != atomize_idx)
    g = group_ids[np.clip(rt, 0, len(group_ids) - 1)]
    B, N = m.shape
    counts = np.zeros((B, n_groups), dtype=np.float64)
    for b in range(B):
        np.add.at(counts[b], g[b], res_mask[b].astype(np.float64))
    gathered = np.take_along_axis(counts, g, axis=1)
    weights = res_mask.astype(np.float64) / np.maximum(gathered, 1.0)
    res_sum = res_mask.sum(axis=-1, keepdims=True).astype(np.float64)
    w_sum = np.maximum(weights.sum(axis=-1, keepdims=True), 1.0)
    weights = weights * res_sum / w_sum
    blended = np.where(res_mask, (1.0 - balanced_fraction) + balanced_fraction * weights, 1.0)
    return blended * m.astype(np.float64)


def kl_penalty(
    mean: np.ndarray,
    log_scale: np.ndarray,
    mask: np.ndarray,
    weight: float = 1e-4,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Gaussian KL penalty and analytic gradients (losses, d_mean, d_log_scale) of kl_w.mean()."""
    mu = np.asarray(mean, dtype=np.float64)
    ls = np.asarray(log_scale, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    B = mu.shape[0]
    nres = np.maximum(m.sum(axis=-1).astype(np.float64), 1.0)  # [B]
    exp2 = np.exp(2.0 * ls)
    m3 = m[..., None].astype(np.float64)
    kl_comp = 0.5 * (exp2 + mu * mu - 1.0 - 2.0 * ls) * m3
    kl_now = kl_comp.sum(axis=(-1, -2)) / nres  # [B]
    kl_w = kl_now * float(weight)
    coeff = (float(weight) / (B * nres))[:, None, None] * m3
    d_mean = coeff * mu
    d_log_scale = coeff * (exp2 - 1.0)
    return {"kl_now": kl_now, "kl_w": kl_w}, d_mean, d_log_scale


def struct_rec_loss(
    coors_nm_pred: np.ndarray,
    coors_nm_true: np.ndarray,
    loss_mask: np.ndarray,
    atom37_mask: np.ndarray,
    loss_ty: str = "l2",
    weight: float = 1.0,
    reduce_mode: str = "sum",
    token_weights: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """All-atom coordinate reconstruction loss and analytic gradient w.r.t. coors_nm_pred."""
    if loss_ty not in {"l1", "l2", "l12"}:
        raise ValueError(f"Unknown structure loss type: {loss_ty}")
    pred = np.asarray(coors_nm_pred, dtype=np.float64)
    true = np.asarray(coors_nm_true, dtype=np.float64)
    m = np.asarray(loss_mask, dtype=bool)
    am = np.asarray(atom37_mask, dtype=bool) & m[..., None]
    B = pred.shape[0]
    nres = np.maximum(m.sum(axis=-1).astype(np.float64), 1.0)  # [B]
    nat = np.maximum((am.sum(axis=-1) * m).astype(np.float64), 1.0)  # [B, N]
    tw = np.ones_like(m, dtype=np.float64) if token_weights is None else np.asarray(token_weights, dtype=np.float64)

    am4 = am[..., None].astype(np.float64)
    err = (true - pred) * am4  # [B, N, 37, 3]

    def _reduce(x: np.ndarray) -> np.ndarray:
        s = x.sum(axis=(-1, -2))  # [B, N]
        if reduce_mode == "mean":
            s = s / nat
        s = s * tw
        return s.sum(axis=-1) / nres  # [B]

    err_l1 = _reduce(np.abs(err)) * float(weight)
    err_l2 = _reduce(err * err) * float(weight)

    scale = (float(weight) * tw / (B * nres[:, None]))  # [B, N]
    if reduce_mode == "mean":
        scale = scale / nat
    scale4 = scale[..., None, None] * am4

    d_pred = np.zeros_like(pred, dtype=np.float64)
    if loss_ty in ("l2", "l12"):
        d_pred = d_pred + (-2.0 * err) * scale4
    if loss_ty in ("l1", "l12"):
        d_pred = d_pred + (-np.sign(err)) * scale4

    return {"struct_l1": err_l1, "struct_l2": err_l2}, d_pred


def seq_rec_loss(
    seq_logits: np.ndarray,
    residue_type: np.ndarray,
    loss_mask: np.ndarray,
    weight: float = 1.0,
    token_weights: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """147-class residue-type cross-entropy loss and analytic gradient w.r.t. seq_logits."""
    logits = np.asarray(seq_logits, dtype=np.float64)
    m = np.asarray(loss_mask, dtype=bool)
    rt = np.asarray(residue_type, dtype=np.int64) * m.astype(np.int64)
    B, N, C = logits.shape
    nres = np.maximum(m.sum(axis=-1).astype(np.float64), 1.0)  # [B]
    tw = np.ones((B, N), dtype=np.float64) if token_weights is None else np.asarray(token_weights, dtype=np.float64)

    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_z = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    log_p = shifted - log_z
    probs = np.exp(log_p)

    target_log_p = np.take_along_axis(log_p, rt[..., None], axis=-1)[..., 0]
    ce = -target_log_p * tw * m.astype(np.float64)
    ce_seq = ce.sum(axis=-1) / nres * float(weight)

    one_hot = np.zeros_like(probs)
    np.put_along_axis(one_hot, rt[..., None], 1.0, axis=-1)
    coeff = (float(weight) * tw * m.astype(np.float64) / (B * nres[:, None]))[..., None]
    d_logits = (probs - one_hot) * coeff
    return {"ce_seq": ce_seq}, d_logits


def atom_presence_loss(
    atom_presence_logits: np.ndarray,
    atom37_mask: np.ndarray,
    residue_type: np.ndarray,
    residue_atom_mask: np.ndarray,
    loss_mask: np.ndarray,
    weight: float = 1.0,
    token_weights: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Atom-presence BCE loss over legal slots and analytic gradient w.r.t. atom_presence_logits."""
    logits = np.asarray(atom_presence_logits, dtype=np.float64)
    target = np.asarray(atom37_mask, dtype=np.float64)
    m = np.asarray(loss_mask, dtype=bool)
    rt = np.asarray(residue_type, dtype=np.int64)
    ram = np.asarray(residue_atom_mask, dtype=bool)
    B, N, _ = logits.shape
    nres = np.maximum(m.sum(axis=-1).astype(np.float64), 1.0)
    tw = np.ones((B, N), dtype=np.float64) if token_weights is None else np.asarray(token_weights, dtype=np.float64)

    slots = (ram[np.clip(rt, 0, ram.shape[0] - 1)] & m[..., None]).astype(np.float64)
    n_slots = np.maximum(slots.sum(axis=-1), 1.0)  # [B, N]

    # Numerically stable BCE with logits: max(x, 0) - x*y + log(1 + exp(-|x|))
    bce = np.maximum(logits, 0.0) - logits * target + np.log1p(np.exp(-np.abs(logits)))
    per_tok = (bce * slots).sum(axis=-1) / n_slots * float(weight) * tw
    loss = per_tok.sum(axis=-1) / nres  # [B]

    sig = np.where(logits >= 0.0, 1.0 / (1.0 + np.exp(-logits)), np.exp(logits) / (1.0 + np.exp(logits)))
    coeff = (float(weight) * tw / (B * nres[:, None] * n_slots))[..., None] * slots
    d_logits = (sig - target) * coeff
    return {"atom_presence_bce": loss}, d_logits


def rfd4_ae_loss(
    outputs: dict[str, np.ndarray],
    batch: dict[str, np.ndarray],
    residue_atom_mask: np.ndarray,
    *,
    kl_weight: float = 1e-4,
    struct_type: str = "l2",
    struct_weight: float = 1.0,
    seq_weight: float = 1.0,
    atom_presence_weight: float = 1.0,
    balanced_fraction: float = 0.25,
    reduce_mode: str = "sum",
) -> tuple[float, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Full upstream RFD4 AE objective: returns (total_scalar, per_term_losses, grads)."""
    loss_mask = ae_supervision_mask(batch)
    tw = None
    if balanced_fraction > 0.0:
        tw = blended_token_weights(batch["residue_type"], loss_mask, balanced_fraction=balanced_fraction)
    elif "loss_weight" in batch and batch["loss_weight"] is not None:
        tw = np.asarray(batch["loss_weight"], dtype=np.float64)

    kl_d, d_mean, d_log_scale = kl_penalty(
        outputs["mean"], outputs["log_scale"], loss_mask, weight=kl_weight
    )
    coords_nm_true = (
        np.asarray(batch["coords_nm"], dtype=np.float64)
        if "coords_nm" in batch
        else np.asarray(batch["coords"], dtype=np.float64) / 10.0
    )
    st_d, d_coors = struct_rec_loss(
        outputs["coors_nm"],
        coords_nm_true,
        loss_mask,
        batch["atom37_mask"],
        loss_ty=struct_type,
        weight=struct_weight,
        reduce_mode=reduce_mode,
        token_weights=tw,
    )
    sq_d, d_seq = seq_rec_loss(
        outputs["seq_logits"],
        batch["residue_type"],
        loss_mask,
        weight=seq_weight,
        token_weights=tw,
    )
    ap_d, d_ap = atom_presence_loss(
        outputs["atom_presence_logits"],
        batch["atom37_mask"],
        batch["residue_type"],
        residue_atom_mask,
        loss_mask,
        weight=atom_presence_weight,
        token_weights=tw,
    )

    losses = {**kl_d, **st_d, **sq_d, **ap_d}
    struct_keys = {"l1": ("struct_l1",), "l2": ("struct_l2",), "l12": ("struct_l1", "struct_l2")}[struct_type]
    total = float(sum(losses[k].mean() for k in ("kl_w", "ce_seq", "atom_presence_bce") + struct_keys))
    grads = {
        "mean": d_mean,
        "log_scale": d_log_scale,
        "coors_nm": d_coors,
        "seq_logits": d_seq,
        "atom_presence_logits": d_ap,
    }
    return total, losses, grads


register(
    Objective(
        name="rfd4-ae",
        fn=rfd4_ae_loss,
        weights=dict(DEFAULT_WEIGHTS),
        rollout=1,
        terms=("kl_w", "struct_l2", "ce_seq", "atom_presence_bce"),
        doc="RFD4-Proteina autoencoder VAE + all-atom reconstruction + sequence CE + atom presence BCE.",
    )
)
