"""Plug-and-play custom conditioning channel registry for tt_bio.

Model-agnostic registry and projection hooks for adding custom sequence ([B, L, C]),
pair ([B, L, L, C]), or global ([B, C]) conditioning channels into both inference and
training trunks (e.g. RFD4 flow-matching).

Design invariants:
- **Zero overhead when empty:** if no channels target a representation, apply_*
  returns the input tensor unchanged without allocating or launching any op.
- **No silent zero-fill:** if a channel's feature key is missing from a batch and no
  extractor is provided, KeyError is raised naming the channel.
- **Inference-safe:** no imports from `tt_bio.train`, `tt_bio.autograd`, or `ttnn`.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Literal, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "ChannelSpec",
    "ConditioningChannel",
    "ConditioningRegistry",
    "ConditioningSpec",
    "is_factory_spec",
    "wire_conditioning",
    "load_registry",
    "developability_channels",
    "renal_clearance_channels",
]

# The declarative half lives in a stdlib-only module so the JapanFold API can ship and
# import it without numpy or torch (deploy/aws/image.sh), and validate a submitted
# cond_spec with the same parser the sampler will use. Re-exported here: this module
# stays the one import site for conditioning.
from tt_bio.cond_spec import (   # noqa: F401
    ChannelKind,
    TargetSlot,
    InitMode,
    ChannelSpec,
    ConditioningSpec,
    is_factory_spec,
    _CHANNEL_KEYS,
    _DEFAULT_TARGET,
    _INIT_MODES,
    _VALID_TARGETS,
    _as_mapping,
    _channel_from_entry,
)


class ConditioningChannel:
    """One conditioning channel: feature extraction, shape validation, and projection."""

    def __init__(self, spec: ChannelSpec, projector=None):
        import torch

        self.spec = spec
        self.target: TargetSlot = spec.resolved_target()
        self.projector: Optional[torch.nn.Module] = projector
        if self.projector is None and spec.out_dim is not None:
            self.projector = self._build_projector(spec.out_dim)

    def _build_projector(self, out_dim: int):
        import torch

        lin = torch.nn.Linear(self.spec.in_dim, out_dim, bias=self.spec.bias, dtype=torch.float32)
        with torch.no_grad():
            if self.spec.init == "zero":
                lin.weight.zero_()
                if lin.bias is not None:
                    lin.bias.zero_()
            elif self.spec.init == "normal":
                torch.nn.init.normal_(lin.weight, mean=0.0, std=0.02)
                if lin.bias is not None:
                    lin.bias.zero_()
            elif self.spec.init == "xavier":
                torch.nn.init.xavier_uniform_(lin.weight)
                if lin.bias is not None:
                    lin.bias.zero_()
            else:
                raise ValueError(f"Unknown init mode {self.spec.init!r}")
        return lin

    def resolve_dim(self, out_dim: int) -> None:
        if self.projector is None:
            self.projector = self._build_projector(int(out_dim))

    def _extract(self, batch: dict):
        import torch

        if self.spec.extractor is not None:
            raw = self.spec.extractor(batch)
        elif self.spec.name in batch:
            raw = batch[self.spec.name]
        elif isinstance(batch.get("cond"), dict) and self.spec.name in batch["cond"]:
            raw = batch["cond"][self.spec.name]
        else:
            raise KeyError(
                f"Conditioning channel {self.spec.name!r} missing from batch "
                f"(checked batch[{self.spec.name!r}] and batch['cond'][{self.spec.name!r}]). "
                f"Never silently zero-filling missing conditioning features."
            )
        t = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(np.asarray(raw))
        t = t.to(dtype=torch.float32)
        self._validate_shape(t)
        return t

    def _validate_shape(self, t) -> None:
        kind = self.spec.kind
        expected_ndim = {"sequence": 3, "pair": 4, "global": 2}[kind]
        if t.ndim != expected_ndim:
            raise ValueError(
                f"Conditioning channel {self.spec.name!r} ({kind}) expected {expected_ndim}D "
                f"tensor, got shape {tuple(t.shape)}"
            )
        if int(t.shape[-1]) != self.spec.in_dim:
            raise ValueError(
                f"Conditioning channel {self.spec.name!r} expected in_dim={self.spec.in_dim}, "
                f"got shape {tuple(t.shape)}"
            )
        if kind == "pair" and int(t.shape[1]) != int(t.shape[2]):
            raise ValueError(
                f"Pair conditioning channel {self.spec.name!r} must be square on L, "
                f"got shape {tuple(t.shape)}"
            )

    def forward(self, batch: dict, *, seq_len: Optional[int] = None, mask=None, x=None):
        if self.projector is None:
            raise RuntimeError(
                f"Conditioning channel {self.spec.name!r} has unresolved out_dim; "
                f"call registry.resolve_dims(...) or specify out_dim at registration."
            )
        if x is None:
            x = self._extract(batch)
        p0 = next(self.projector.parameters(), None)
        if p0 is not None and x.dtype != p0.dtype:
            x = x.to(dtype=p0.dtype)
        y = self.projector(x)
        if self.spec.scale != 1.0:
            y = y * self.spec.scale
        if self.spec.kind == "global":
            # [B, D] -> [B, 1, D] (or [B, L, D] if seq_len provided)
            y = y.unsqueeze(1)
            if seq_len is not None:
                y = y.expand(y.shape[0], int(seq_len), y.shape[-1])
        if mask is not None:
            import torch

            m = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(np.asarray(mask))
            m = m.to(dtype=y.dtype, device=y.device)
            if self.spec.kind == "pair":
                # mask may be [B, L] or [B, L, L]
                if m.ndim == 2:
                    m = m[:, :, None] * m[:, None, :]
                y = y * m[..., None]
            else:
                if m.ndim == 2:
                    y = y * m[..., None]
                else:
                    y = y * m
        return y


class ConditioningRegistry:
    """Registry of custom conditioning channels with projection layers and hooks."""

    def __init__(self) -> None:
        self._channels: Dict[str, ConditioningChannel] = {}

    def __len__(self) -> int:
        return len(self._channels)

    def __bool__(self) -> bool:
        return bool(self._channels)

    def __contains__(self, name: str) -> bool:
        return name in self._channels

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(self._channels.keys())

    def register(
        self,
        name: str,
        kind: ChannelKind,
        in_dim: int,
        out_dim: Optional[int] = None,
        *,
        target: Optional[TargetSlot] = None,
        extractor: Optional[Callable[[dict], Any]] = None,
        projector=None,
        bias: bool = True,
        init: InitMode = "zero",
        scale: float = 1.0,
    ) -> ConditioningChannel:
        if name in self._channels:
            raise ValueError(f"Conditioning channel {name!r} is already registered")
        if kind not in _DEFAULT_TARGET:
            raise ValueError(f"Invalid channel kind {kind!r}; expected one of {tuple(_DEFAULT_TARGET)}")
        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        spec = ChannelSpec(
            name=name,
            kind=kind,
            in_dim=int(in_dim),
            out_dim=None if out_dim is None else int(out_dim),
            target=target,
            extractor=extractor,
            bias=bool(bias),
            init=init,
            scale=float(scale),
        )
        ch = ConditioningChannel(spec, projector=projector)
        self._channels[name] = ch
        return ch

    def unregister(self, name: str) -> None:
        self._channels.pop(name, None)

    def resolve_dims(
        self,
        *,
        seq_dim: Optional[int] = None,
        pair_dim: Optional[int] = None,
        cond_dim: Optional[int] = None,
    ) -> None:
        dims = {"seq": seq_dim, "pair": pair_dim, "cond": cond_dim}
        for ch in self._channels.values():
            d = dims.get(ch.target)
            if d is not None:
                ch.resolve_dim(d)

    def channels_for(
        self,
        target: TargetSlot,
        *,
        channels: Optional[Sequence[str] | set[str] | frozenset[str]] = None,
    ) -> Tuple[ConditioningChannel, ...]:
        if channels is None:
            return tuple(ch for ch in self._channels.values() if ch.target == target)
        allow = set(channels)
        return tuple(ch for ch in self._channels.values() if ch.target == target and ch.spec.name in allow)

    def has_target(
        self,
        target: TargetSlot,
        *,
        channels: Optional[Sequence[str] | set[str] | frozenset[str]] = None,
    ) -> bool:
        if channels is None:
            return any(ch.target == target for ch in self._channels.values())
        allow = set(channels)
        return any(ch.target == target and ch.spec.name in allow for ch in self._channels.values())

    def validate_channels(self, names) -> None:
        unknown = sorted(set(names) - set(self._channels))
        if unknown:
            raise ValueError(
                f"Unknown conditioning channel(s) {unknown}; registered channels: {list(self._channels)}"
            )

    def _delta(
        self,
        target: TargetSlot,
        batch: dict,
        *,
        seq_len: Optional[int] = None,
        mask=None,
        extracted=None,
        channels=None,
    ):
        chs = self.channels_for(target, channels=channels)
        if not chs:
            return None
        total = None
        for ch in chs:
            x = None if extracted is None else extracted.get(ch.spec.name)
            term = ch.forward(batch, seq_len=seq_len, mask=mask, x=x)
            total = term if total is None else (total + term)
        return total

    def delta_sequence(self, batch: dict, *, seq_len: Optional[int] = None, mask=None, extracted=None, channels=None):
        return self._delta("seq", batch, seq_len=seq_len, mask=mask, extracted=extracted, channels=channels)

    def delta_pair(self, batch: dict, *, mask=None, extracted=None, channels=None):
        return self._delta("pair", batch, mask=mask, extracted=extracted, channels=channels)

    def delta_cond(self, batch: dict, *, seq_len: Optional[int] = None, mask=None, extracted=None, channels=None):
        return self._delta("cond", batch, seq_len=seq_len, mask=mask, extracted=extracted, channels=channels)

    def apply_sequence(self, s, batch: dict, *, mask=None, channels=None):
        """Add all channels targeting seq to s. Returns s unchanged if none."""
        if not self.has_target("seq", channels=channels):
            return s
        seq_len = int(s.shape[1]) if s.ndim >= 2 else None
        d = self.delta_sequence(batch, seq_len=seq_len, mask=mask, channels=channels)
        return s + d.to(dtype=s.dtype, device=s.device)

    def apply_pair(self, z, batch: dict, *, mask=None, channels=None):
        """Add all channels targeting pair to z. Returns z unchanged if none."""
        if not self.has_target("pair", channels=channels):
            return z
        d = self.delta_pair(batch, mask=mask, channels=channels)
        return z + d.to(dtype=z.dtype, device=z.device)

    def apply_cond(self, c, batch: dict, *, mask=None, channels=None):
        """Add all channels targeting cond to c. Returns c unchanged if none."""
        if not self.has_target("cond", channels=channels):
            return c
        seq_len = int(c.shape[1]) if c.ndim >= 2 else None
        d = self.delta_cond(batch, seq_len=seq_len, mask=mask, channels=channels)
        return c + d.to(dtype=c.dtype, device=c.device)

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Any]]:
        for name, ch in self._channels.items():
            if ch.projector is None:
                continue
            for pn, p in ch.projector.named_parameters():
                if p.requires_grad:
                    yield f"{prefix}{name}.{pn}", p

    def state_dict(self) -> Dict[str, Any]:
        return {
            name: ch.projector.state_dict()
            for name, ch in self._channels.items()
            if ch.projector is not None
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for name, ch in self._channels.items():
            if name not in state:
                raise KeyError(f"Conditioning channel {name!r} missing from state_dict")
            if ch.projector is None:
                raise RuntimeError(f"Conditioning channel {name!r} has unresolved projector")
            ch.projector.load_state_dict(state[name])

    def gradcheck_fp64(
        self,
        batch: dict,
        *,
        seq_len: Optional[int] = None,
        mask=None,
        eps: float = 1e-6,
        tol: float = 1e-4,
        seed: int = 0,
        break_arm: bool = False,
    ) -> Dict[str, Any]:
        """L1 central-FD gradcheck in float64 for every registered channel's parameters.

        When break_arm=True, negates the first parameter's analytic gradient so the
        control arm MUST fail (verifying the check has teeth).
        """
        import copy
        import torch

        rng = np.random.default_rng(seed)
        results: Dict[str, Dict[str, float]] = {}
        worst = 0.0
        first = True

        for name, ch in self._channels.items():
            if ch.projector is None:
                raise RuntimeError(f"Channel {name!r} has unresolved projector")
            proj64 = copy.deepcopy(ch.projector).to(dtype=torch.float64)
            ch64 = ConditioningChannel(ch.spec, projector=proj64)

            def _eval():
                return ch64.forward(batch, seq_len=seq_len, mask=mask)

            # Build deterministic upstream cotangent in fp64
            y0 = _eval()
            cot = torch.from_numpy(rng.standard_normal(tuple(y0.shape))).to(dtype=torch.float64)
            loss = (y0 * cot).sum()
            for p in proj64.parameters():
                p.grad = None
            loss.backward()

            for pn, p in proj64.named_parameters():
                key = f"{name}.{pn}"
                g_ana = p.grad.detach().clone().numpy()
                if break_arm and first:
                    g_ana = -g_ana
                    first = False
                g_fd = np.zeros_like(g_ana)
                flat_p = p.detach().view(-1)
                flat_fd = g_fd.reshape(-1)
                # Sample up to 64 elements deterministically for fast O(1) L1 check
                n_el = flat_p.numel()
                idxs = (
                    np.arange(n_el)
                    if n_el <= 64
                    else rng.choice(n_el, size=64, replace=False)
                )
                with torch.no_grad():
                    for idx in idxs:
                        orig = float(flat_p[idx].item())
                        flat_p[idx] = orig + eps
                        lp = float((_eval() * cot).sum().item())
                        flat_p[idx] = orig - eps
                        lm = float((_eval() * cot).sum().item())
                        flat_p[idx] = orig
                        flat_fd[idx] = (lp - lm) / (2.0 * eps)
                a_sub = g_ana.reshape(-1)[idxs]
                f_sub = flat_fd[idxs]
                denom = max(float(np.linalg.norm(f_sub)), 1e-12)
                rel = float(np.linalg.norm(a_sub - f_sub) / denom)
                results[key] = {"rel_err": rel, "n_checked": int(len(idxs))}
                worst = max(worst, rel)

        return {
            "passed": bool(worst <= tol),
            "worst_rel_err": float(worst),
            "tol": float(tol),
            "break_arm": bool(break_arm),
            "params": results,
        }


def load_registry(spec: str) -> ConditioningRegistry:
    """Load a ConditioningRegistry from 'module.path:factory_fn'."""
    if ":" not in spec:
        raise ValueError(f"Expected 'module:callable' for cond spec, got {spec!r}")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    reg = fn()
    if not isinstance(reg, ConditioningRegistry):
        raise TypeError(f"{spec} returned {type(reg).__name__}, expected ConditioningRegistry")
    return reg


# Standard Kyte-Doolittle hydrophobicity, pH-7.4 net charge, and beta-aggregation propensity
# indexed by standard 20-AA order (A, R, N, D, C, Q, E, G, H, I, L, K, M, F, P, S, T, W, Y, V)
# plus pad/unknown entries up to 32.
_AA_CHARGE = np.array(
    [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.1, 0.0,
     0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [0.0] * 12,
    dtype=np.float32,
)
_AA_HYDRO = np.array(
    [1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5,
     3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2] + [0.0] * 12,
    dtype=np.float32,
) / 4.5
_AA_AGG = np.array(
    [0.1, -0.6, -0.3, -0.6, 0.4, -0.2, -0.6, -0.4, -0.2, 0.9,
     0.8, -0.7, 0.5, 0.9, -0.8, -0.2, 0.1, 0.7, 0.7, 0.8] + [0.0] * 12,
    dtype=np.float32,
)
# Oxidation susceptibility in standard 20-AA order (M=12, C=4, W=17, H=8, Y=18).
_AA_OXIDATION = np.array(
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.4, 0.0,
     0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.3, 0.0] + [0.0] * 12,
    dtype=np.float32,
)


def _lookup_explicit(batch: dict, *keys: str):
    import torch

    cond = batch.get("cond")
    for k in keys:
        if k in batch:
            raw = batch[k]
            return raw if isinstance(raw, torch.Tensor) else torch.as_tensor(np.asarray(raw), dtype=torch.float32)
        if isinstance(cond, dict) and k in cond:
            raw = cond[k]
            return raw if isinstance(raw, torch.Tensor) else torch.as_tensor(np.asarray(raw), dtype=torch.float32)
    return None


def _extract_res_dev(batch: dict):
    import torch

    rt = batch["residue_type"]
    rt_np = rt.detach().cpu().numpy() if isinstance(rt, torch.Tensor) else np.asarray(rt)
    idx = np.clip(rt_np.astype(np.int64), 0, len(_AA_CHARGE) - 1)
    feats = np.stack([_AA_CHARGE[idx], _AA_HYDRO[idx], _AA_AGG[idx]], axis=-1)
    return torch.from_numpy(feats)


def _extract_pair_dev(batch: dict):
    import torch

    rt = batch["residue_type"]
    rt_np = rt.detach().cpu().numpy() if isinstance(rt, torch.Tensor) else np.asarray(rt)
    idx = np.clip(rt_np.astype(np.int64), 0, len(_AA_CHARGE) - 1)
    q = _AA_CHARGE[idx]
    h = _AA_HYDRO[idx]
    # [B, L, L, 2]: electrostatic charge product + hydrophobic patch product
    qq = q[:, :, None] * q[:, None, :]
    hh = np.maximum(h[:, :, None], 0.0) * np.maximum(h[:, None, :], 0.0)
    return torch.from_numpy(np.stack([qq, hh], axis=-1))


def _extract_global_dev(batch: dict):
    import torch

    if "global_targets" in batch:
        g = batch["global_targets"]
        return g if isinstance(g, torch.Tensor) else torch.as_tensor(np.asarray(g), dtype=torch.float32)
    # Deterministic per-example target [solubility_target, tm_target] derived from sequence stats
    rt = batch["residue_type"]
    rt_np = rt.detach().cpu().numpy() if isinstance(rt, torch.Tensor) else np.asarray(rt)
    idx = np.clip(rt_np.astype(np.int64), 0, len(_AA_CHARGE) - 1)
    mask = batch.get("padding_mask")
    if mask is not None:
        m = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
        denom = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
        mean_h = (_AA_HYDRO[idx] * m).sum(axis=1, keepdims=True) / denom
        mean_q = (np.abs(_AA_CHARGE[idx]) * m).sum(axis=1, keepdims=True) / denom
    else:
        mean_h = _AA_HYDRO[idx].mean(axis=1, keepdims=True)
        mean_q = np.abs(_AA_CHARGE[idx]).mean(axis=1, keepdims=True)
    # Target: higher solubility (-mean_h) and thermostability (0.5 + mean_q)
    out = np.concatenate([-mean_h, 0.5 + mean_q], axis=-1).astype(np.float32)
    return torch.from_numpy(out)


def developability_channels(init: InitMode = "zero") -> ConditioningRegistry:
    """Reference recipe: protein developability conditioning (sequence + pair + global)."""
    reg = ConditioningRegistry()
    reg.register(
        "res_developability",
        kind="sequence",
        in_dim=3,
        target="seq",
        extractor=_extract_res_dev,
        init=init,
    )
    reg.register(
        "pair_developability",
        kind="pair",
        in_dim=2,
        target="pair",
        extractor=_extract_pair_dev,
        init=init,
    )
    reg.register(
        "global_developability",
        kind="global",
        in_dim=2,
        target="cond",
        extractor=_extract_global_dev,
        init=init,
    )
    return reg


# Standard 20-AA indices for sequence-motif detection:
# N=2, D=3, C=4, G=7, M=12, S=15, W=17.
_DEAMID_PAIRS = ((2, 7), (2, 15), (3, 7), (3, 15))  # NG, NS, DG, DS
_OX_CLUSTER_AA = (4, 12, 17)  # C, M, W


def _extract_res_renal_clearance(batch: dict):
    import torch

    explicit = _lookup_explicit(batch, "res_renal_clearance")
    if explicit is not None:
        return explicit
    rt = batch["residue_type"]
    rt_np = rt.detach().cpu().numpy() if isinstance(rt, torch.Tensor) else np.asarray(rt)
    idx = np.clip(rt_np.astype(np.int64), 0, len(_AA_CHARGE) - 1)
    q = _AA_CHARGE[idx]
    h = _AA_HYDRO[idx]
    ox = _AA_OXIDATION[idx]
    agg = _AA_AGG[idx]

    motif = np.zeros_like(q, dtype=np.float32)
    if idx.shape[1] >= 2:
        left, right = idx[:, :-1], idx[:, 1:]
        pair_hit = np.zeros(left.shape, dtype=bool)
        for a, b in _DEAMID_PAIRS:
            pair_hit |= (left == a) & (right == b)
        ox_l = np.isin(left, _OX_CLUSTER_AA)
        ox_r = np.isin(right, _OX_CLUSTER_AA)
        pair_hit |= ox_l & ox_r
        mask = batch.get("padding_mask")
        if mask is not None:
            m = (mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)) > 0
            pair_hit &= m[:, :-1] & m[:, 1:]
        motif[:, :-1] = np.where(pair_hit, 1.0, motif[:, :-1])
        motif[:, 1:] = np.where(pair_hit, 1.0, motif[:, 1:])

    feats = np.stack([q, h, ox, motif, agg], axis=-1).astype(np.float32)
    return torch.from_numpy(feats)


def _extract_pair_renal_clearance(batch: dict):
    explicit = _lookup_explicit(batch, "pair_renal_clearance")
    if explicit is not None:
        return explicit
    return _extract_pair_dev(batch)


def _extract_global_energetics(batch: dict):
    import torch

    explicit = _lookup_explicit(batch, "global_energetics", "energetics")
    if explicit is not None:
        return explicit
    rt = batch["residue_type"]
    rt_np = rt.detach().cpu().numpy() if isinstance(rt, torch.Tensor) else np.asarray(rt)
    idx = np.clip(rt_np.astype(np.int64), 0, len(_AA_CHARGE) - 1)
    q = _AA_CHARGE[idx]
    h = _AA_HYDRO[idx]
    ox = _AA_OXIDATION[idx]
    mask = batch.get("padding_mask")
    if mask is not None:
        m = (mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)).astype(np.float32)
        valid = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
        mean_q = (q * m).sum(axis=1, keepdims=True) / valid
        mean_h = (h * m).sum(axis=1, keepdims=True) / valid
        mean_ox = (ox * m).sum(axis=1, keepdims=True) / valid
        size_proxy = valid / 256.0
    else:
        mean_q = q.mean(axis=1, keepdims=True)
        mean_h = h.mean(axis=1, keepdims=True)
        mean_ox = ox.mean(axis=1, keepdims=True)
        size_proxy = np.full((idx.shape[0], 1), float(idx.shape[1]) / 256.0, dtype=np.float32)
    out = np.concatenate([mean_q, mean_h, mean_ox, size_proxy], axis=-1).astype(np.float32)
    return torch.from_numpy(out)


def renal_clearance_channels(init: InitMode = "zero") -> ConditioningRegistry:
    """Biophysical renal-clearance & developability conditioning recipe.

    Combines per-residue charge, hydrophobicity, oxidation susceptibility, local
    oxidation/deamidation motifs, and aggregation propensity (sequence), electrostatic
    and hydrophobic surface patches (pair), and global energetics / size clearance
    targets (global). Consumes explicit ``cond/<channel>`` tensors when supplied in a
    batch and falls back to sequence-derived biophysical descriptors otherwise.
    """
    reg = ConditioningRegistry()
    reg.register(
        "res_renal_clearance",
        kind="sequence",
        in_dim=5,
        target="seq",
        extractor=_extract_res_renal_clearance,
        init=init,
    )
    reg.register(
        "pair_renal_clearance",
        kind="pair",
        in_dim=2,
        target="pair",
        extractor=_extract_pair_renal_clearance,
        init=init,
    )
    reg.register(
        "global_energetics",
        kind="global",
        in_dim=4,
        target="cond",
        extractor=_extract_global_energetics,
        init=init,
    )
    return reg


def wire_conditioning(conditioning: Any) -> Any:
    """What a fleet run should put in its config for `conditioning`.

    A `module.path:factory_fn` spec crosses as itself: the worker imports the module. A YAML
    file, mapping or `ConditioningSpec` crosses as plain declarations, because a path on the
    submitting host means nothing on a worker. Raises here, on the submitting host, if the
    spec is unreadable or malformed, so the fleet is never asked to run a bad spec.
    """
    if conditioning is None:
        return None
    if is_factory_spec(conditioning):
        return str(conditioning).strip()
    return ConditioningSpec.from_any(conditioning).to_dict()
