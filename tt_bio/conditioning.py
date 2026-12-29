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

ChannelKind = Literal["sequence", "pair", "global"]
TargetSlot = Literal["seq", "pair", "cond"]
InitMode = Literal["zero", "normal", "xavier"]

_DEFAULT_TARGET: Dict[ChannelKind, TargetSlot] = {
    "sequence": "seq",
    "pair": "pair",
    "global": "cond",
}

_VALID_TARGETS: Dict[ChannelKind, Tuple[TargetSlot, ...]] = {
    "sequence": ("seq", "cond"),
    "pair": ("pair",),
    "global": ("cond", "seq"),
}


@dataclass(frozen=True)
class ChannelSpec:
    """Immutable specification for a registered conditioning channel."""

    name: str
    kind: ChannelKind
    in_dim: int
    out_dim: Optional[int] = None
    target: Optional[TargetSlot] = None
    extractor: Optional[Callable[[dict], Any]] = None
    bias: bool = True
    init: InitMode = "zero"
    scale: float = 1.0

    def resolved_target(self) -> TargetSlot:
        t = _DEFAULT_TARGET[self.kind] if self.target is None else self.target
        if t not in _VALID_TARGETS[self.kind]:
            raise ValueError(
                f"Channel {self.name!r} of kind {self.kind!r} cannot target {t!r}; "
                f"valid targets: {_VALID_TARGETS[self.kind]}"
            )
        return t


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


_CHANNEL_KEYS = ("kind", "in_dim", "out_dim", "target", "bias", "init", "scale")
_INIT_MODES = ("zero", "normal", "xavier")


def is_factory_spec(spec: Any) -> bool:
    """True for a `module.path:factory_fn` string (and not a path to an existing file)."""
    if not isinstance(spec, str):
        return False
    text = spec.strip()
    if ":" not in text or os.path.exists(text):
        return False
    mod, _, fn = text.partition(":")
    return bool(mod) and bool(fn) and "/" not in text and "\n" not in text


def _as_mapping(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "items") and not isinstance(obj, (str, bytes)):
        return dict(obj.items())
    return None


def _channel_from_entry(name: Any, entry: Any, where: str) -> ChannelSpec:
    """One `ChannelSpec` from `in_dim` (an int) or a mapping of channel fields."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where}: channel name must be a non-empty string, got {name!r}")
    name = name.strip()
    if len(name) > 64:
        raise ValueError(f"{where}: channel name {name!r} is longer than 64 characters")

    fields: Dict[str, Any]
    if isinstance(entry, bool):
        raise ValueError(f"{where}: channel {name!r} must be an int in_dim or a mapping, got a bool")
    if isinstance(entry, int):
        fields = {"in_dim": entry}
    else:
        mapping = _as_mapping(entry)
        if mapping is None:
            raise ValueError(
                f"{where}: channel {name!r} must be an int in_dim or a mapping of channel "
                f"fields, got {type(entry).__name__}"
            )
        fields = {str(k): v for k, v in mapping.items() if str(k) != "name"}
        unknown = [k for k in fields if k not in _CHANNEL_KEYS]
        if unknown:
            raise ValueError(
                f"{where}: channel {name!r} has unknown field(s) {sorted(unknown)}; "
                f"allowed: {list(_CHANNEL_KEYS)}"
            )

    if "in_dim" not in fields or fields["in_dim"] is None:
        raise ValueError(f"{where}: channel {name!r} is missing 'in_dim'")
    in_dim = fields["in_dim"]
    if isinstance(in_dim, bool) or not isinstance(in_dim, int):
        raise ValueError(f"{where}: channel {name!r} 'in_dim' must be an integer, got {in_dim!r}")
    if in_dim <= 0:
        raise ValueError(f"{where}: channel {name!r} 'in_dim' must be positive, got {in_dim}")

    out_dim = fields.get("out_dim")
    if out_dim is not None:
        if isinstance(out_dim, bool) or not isinstance(out_dim, int) or out_dim <= 0:
            raise ValueError(
                f"{where}: channel {name!r} 'out_dim' must be a positive integer, got {out_dim!r}")

    kind = fields.get("kind") or "sequence"
    if kind not in _DEFAULT_TARGET:
        raise ValueError(
            f"{where}: channel {name!r} has invalid kind {kind!r}; "
            f"expected one of {tuple(_DEFAULT_TARGET)}")

    target = fields.get("target")
    if target is not None and target not in _VALID_TARGETS[kind]:
        raise ValueError(
            f"{where}: channel {name!r} of kind {kind!r} cannot target {target!r}; "
            f"valid targets: {_VALID_TARGETS[kind]}")

    init = fields.get("init") or "zero"
    if init not in _INIT_MODES:
        raise ValueError(
            f"{where}: channel {name!r} has invalid init {init!r}; expected one of {_INIT_MODES}")

    scale = fields.get("scale", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"{where}: channel {name!r} 'scale' must be a number, got {scale!r}")

    bias = fields.get("bias", True)
    if not isinstance(bias, bool):
        raise ValueError(f"{where}: channel {name!r} 'bias' must be true or false, got {bias!r}")

    return ChannelSpec(
        name=name,
        kind=kind,
        in_dim=int(in_dim),
        out_dim=None if out_dim is None else int(out_dim),
        target=target,
        extractor=None,
        bias=bias,
        init=init,
        scale=float(scale),
    )


@dataclass(frozen=True)
class ConditioningSpec:
    """Declarative conditioning channels read from YAML/JSON, a mapping, or a registry.

    The data half of `ConditioningRegistry`: it names channels and their input widths
    without building projectors, so a checkpoint loader can resolve the widths of custom
    features (`tt_bio.rfd4.network._declared_channel_dims`) and an inference run can build
    a real registry with `to_registry()`.

    Accepted shapes (all equivalent)::

        {"channels": {"rlt_binder_pI": 1}}
        {"channels": {"rlt_binder_pI": {"in_dim": 1, "kind": "sequence"}}}
        {"channels": [{"name": "rlt_binder_pI", "in_dim": 1}]}
        {"rlt_binder_pI": 1}
    """

    channels: Tuple[ChannelSpec, ...] = ()

    def __len__(self) -> int:
        return len(self.channels)

    def __bool__(self) -> bool:
        return bool(self.channels)

    def __contains__(self, name: str) -> bool:
        return any(c.name == name for c in self.channels)

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self.channels)

    @property
    def dims(self) -> Dict[str, int]:
        """`{channel_name: in_dim}`."""
        return {c.name: int(c.in_dim) for c in self.channels}

    @classmethod
    def from_dict(cls, data: Any, *, source: str = "cond spec") -> "ConditioningSpec":
        """Build from a mapping: either `{"channels": ...}` or a bare `{name: in_dim}` map."""
        mapping = _as_mapping(data)
        if mapping is None:
            raise ValueError(
                f"{source} must be a mapping of channels, got {type(data).__name__}")
        body: Any = mapping
        if "channels" in mapping:
            extra = [k for k in mapping if k != "channels"]
            if extra:
                raise ValueError(
                    f"{source}: unknown top-level key(s) {sorted(extra)}; "
                    f"with 'channels' present it is the only key allowed")
            body = mapping["channels"]
            if body is None:
                body = {}

        entries: list[Tuple[Any, Any]] = []
        body_map = _as_mapping(body)
        if body_map is not None:
            entries = list(body_map.items())
        elif isinstance(body, (list, tuple)):
            for item in body:
                item_map = _as_mapping(item)
                if item_map is None:
                    raise ValueError(
                        f"{source}: every channel entry must be a mapping with a 'name', "
                        f"got {type(item).__name__}")
                if "name" not in item_map:
                    raise ValueError(f"{source}: channel entry {item_map!r} is missing 'name'")
                entries.append((item_map["name"], item_map))
        else:
            raise ValueError(
                f"{source}: 'channels' must be a mapping or a list, got {type(body).__name__}")

        if not entries:
            raise ValueError(f"{source} declares no channels")

        specs: list[ChannelSpec] = []
        seen: set = set()
        for name, entry in entries:
            spec = _channel_from_entry(name, entry, source)
            if spec.name in seen:
                raise ValueError(f"{source}: channel {spec.name!r} is declared twice")
            seen.add(spec.name)
            spec.resolved_target()   # raises on an impossible kind/target pair
            specs.append(spec)
        return cls(channels=tuple(specs))

    @classmethod
    def from_yaml(cls, path: Any) -> "ConditioningSpec":
        """Build from a YAML (or JSON, a YAML subset) file."""
        import yaml

        p = str(path)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"cond spec file not found: {p}")
        with open(p, "r", encoding="utf-8") as fh:
            try:
                data = yaml.safe_load(fh)
            except Exception as e:
                raise ValueError(f"cond spec {p} is not valid YAML/JSON: {str(e).splitlines()[0]}")
        if data is None:
            raise ValueError(f"cond spec {p} is empty")
        return cls.from_dict(data, source=f"cond spec {os.path.basename(p)}")

    @classmethod
    def from_registry(cls, reg: ConditioningRegistry) -> "ConditioningSpec":
        return cls(channels=tuple(ch.spec for ch in reg._channels.values()))

    @classmethod
    def from_any(cls, obj: Any) -> Optional["ConditioningSpec"]:
        """Build from whatever a caller holds: spec, registry, mapping, YAML path, `MOD:FN`."""
        if obj is None:
            return None
        if isinstance(obj, ConditioningSpec):
            return obj
        if isinstance(obj, ConditioningRegistry):
            return cls.from_registry(obj)
        if isinstance(obj, (str, os.PathLike)):
            text = str(obj).strip()
            if os.path.isfile(text):
                return cls.from_yaml(text)
            if is_factory_spec(text):
                return cls.from_registry(load_registry(text))
            raise ValueError(
                f"cond spec {text!r} is neither an existing YAML/JSON file nor a "
                f"'module.path:factory_fn' spec")
        if _as_mapping(obj) is not None:
            return cls.from_dict(obj)
        raise TypeError(
            f"cond spec must be a ConditioningSpec, ConditioningRegistry, mapping, YAML path, "
            f"or 'module:callable' string, got {type(obj).__name__}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable `{"channels": [...]}`, the shape `from_dict` reads back.

        Refuses a channel carrying an extractor callable: that cannot cross a wire, and
        silently dropping it would change what the run conditions on.
        """
        out = []
        for s in self.channels:
            if s.extractor is not None:
                raise ValueError(
                    f"channel {s.name!r} carries an extractor callable and cannot be "
                    f"serialised; ship its 'module.path:factory_fn' spec instead")
            entry: Dict[str, Any] = {"name": s.name, "kind": s.kind, "in_dim": int(s.in_dim)}
            if s.out_dim is not None:
                entry["out_dim"] = int(s.out_dim)
            if s.target is not None:
                entry["target"] = s.target
            if not s.bias:
                entry["bias"] = False
            if s.init != "zero":
                entry["init"] = s.init
            if s.scale != 1.0:
                entry["scale"] = float(s.scale)
            out.append(entry)
        return {"channels": out}

    def to_registry(self) -> ConditioningRegistry:
        """Build a `ConditioningRegistry` with one zero-initialised channel per declaration."""
        reg = ConditioningRegistry()
        for s in self.channels:
            reg.register(
                s.name, s.kind, s.in_dim, s.out_dim,
                target=s.target, extractor=s.extractor,
                bias=s.bias, init=s.init, scale=s.scale,
            )
        return reg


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
