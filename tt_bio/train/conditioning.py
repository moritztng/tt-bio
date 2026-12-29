"""Training bridge re-export for `tt_bio.conditioning`.

Keeps `ConditioningRegistry` shared between inference (`tt_bio/conditioning.py`) and
training (`tt_bio/train/conditioning.py`) without pulling the training stack into
inference imports. Importing this module attaches `host_params()` onto
`ConditioningRegistry` for optimizer, coverage, and checkpoint integration.
"""

from __future__ import annotations

from typing import Any, Dict

from tt_bio.conditioning import (
    ChannelKind,
    ChannelSpec,
    ConditioningChannel,
    ConditioningRegistry,
    ConditioningSpec,
    InitMode,
    TargetSlot,
    developability_channels,
    load_registry,
    renal_clearance_channels,
)

__all__ = [
    "ChannelSpec",
    "ConditioningChannel",
    "ConditioningRegistry",
    "ConditioningSpec",
    "load_registry",
    "developability_channels",
    "renal_clearance_channels",
]


def _host_params(self: ConditioningRegistry, prefix: str = "cond.") -> Dict[str, Any]:
    """Return {prefix + channel.param: HostParam} for optimizer/checkpoint/coverage."""
    from .bridge import HostParam

    return {nm: HostParam(p) for nm, p in self.named_parameters(prefix=prefix)}


ConditioningRegistry.host_params = _host_params  # type: ignore[attr-defined]
