"""The declarative half of conditioning: what a `cond_spec` may say, and nothing else.

`tt_bio.conditioning` is the runtime: registries, projectors, feature extraction. It
needs numpy and torch. This module is only the *declaration* a run is asked to honour --
channel names, kinds and input widths read from YAML, JSON or a mapping -- and it imports
nothing outside the standard library, so the places that must validate a spec without the
engine's weight of dependencies can import it:

- a checkpoint loader resolving custom feature widths (`tt_bio.rfd4.network`),
- the JapanFold API refusing a malformed `cond_spec` at submit with a 4xx, from a
  container that ships this file and no numpy (`deploy/aws/image.sh`).

One parser, so a spec the API accepts is one the sampler can build, and a spec it refuses
is one that would have failed on a chip after the job was billed.

`ConditioningSpec.to_registry()` and `from_any()` on a live registry do reach the runtime;
they import it inside the call, so importing this module stays free.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Optional, Tuple

__all__ = [
    "ChannelKind",
    "TargetSlot",
    "InitMode",
    "ChannelSpec",
    "ConditioningSpec",
    "is_factory_spec",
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
        if not isinstance(data, dict):
            raise ValueError(
                f"cond spec {p}: top level must be a mapping of channel name to "
                f"channel spec, got {type(data).__name__}"
            )
        return cls.from_dict(data, source=f"cond spec {os.path.basename(p)}")

    @classmethod
    def from_registry(cls, reg) -> "ConditioningSpec":
        return cls(channels=tuple(ch.spec for ch in reg._channels.values()))

    @classmethod
    def from_any(cls, obj: Any) -> Optional["ConditioningSpec"]:
        """Build from whatever a caller holds: spec, registry, mapping, YAML path, `MOD:FN`."""
        if obj is None:
            return None
        if isinstance(obj, ConditioningSpec):
            return obj
        from tt_bio.conditioning import ConditioningRegistry, load_registry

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

    def to_registry(self):
        """Build a `ConditioningRegistry` with one zero-initialised channel per declaration."""
        from tt_bio.conditioning import ConditioningRegistry

        reg = ConditioningRegistry()
        for s in self.channels:
            reg.register(
                s.name, s.kind, s.in_dim, s.out_dim,
                target=s.target, extractor=s.extractor,
                bias=s.bias, init=s.init, scale=s.scale,
            )
        return reg
