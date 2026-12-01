"""OpenDDE v2's ``distance_constraint``: the job-level block resolved to the [N_token, N_token, 5] float32 pair tensor
the constraint embedder projects into the pair representation.

Port of upstream opendde/data/constraint/distance_constraint.py (builder + validator, error messages verbatim) and
json_to_feature.py ``build_distance_constraint_feature`` / ``_distance_constraint_tokens`` (selector resolution).
Selectors use upstream's addressing (``entity`` = 1-based ``sequences`` entry, ``copy`` = 1-based copy within it,
``positions`` = 1-based residue numbers), read off tt-bio's atoms by ``tfg.features.AtomTable``; a selector picks
every token holding an atom it matches, so a ligand selector takes all of the ligand's atom tokens.

Channels: 0 pair_present, 1 pair_min / 32, 2 pair_max / 32, 3 site_present, 4 site_max / 32.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ..tfg.features import AtomTable, _strict_int, _strict_number

MAX_DISTANCE_ANGSTROM = 32.0
N_DISTANCE_CONSTRAINT_CHANNELS = 5


class ConstraintInputError(ValueError):
    """A malformed distance constraint."""


def validate_distance_constraint_tensor(distance: torch.Tensor, *, name: str = "distance_constraint") -> torch.Tensor:
    """Upstream's checks on the canonical tensor; returns it unchanged."""
    if not isinstance(distance, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if distance.ndim < 3 or distance.shape[-3] != distance.shape[-2] \
            or distance.shape[-1] != N_DISTANCE_CONSTRAINT_CHANNELS:
        raise ValueError(f"{name} must have shape [..., N_token, N_token, {N_DISTANCE_CONSTRAINT_CHANNELS}]; "
                         f"got {tuple(distance.shape)}")
    if not torch.is_floating_point(distance):
        raise TypeError(f"{name} must use a floating dtype")
    if not torch.isfinite(distance).all():
        raise ValueError(f"{name} must contain only finite values")
    for channel_name, present in (("pair_present", distance[..., 0]), ("site_present", distance[..., 3])):
        if torch.any((present != 0) & (present != 1)):
            raise ValueError(f"{name} {channel_name} must be binary")
    bounds = distance[..., (1, 2, 4)]
    if torch.any((bounds < 0) | (bounds > 1)):
        raise ValueError(f"{name} normalized bounds must lie in [0, 1]")
    pair_present, site_present = distance[..., 0].bool(), distance[..., 3].bool()
    pair_min, pair_max, site_max = distance[..., 1], distance[..., 2], distance[..., 4]
    if torch.any(pair_present & (pair_min > pair_max)):
        raise ValueError(f"{name} pair distance constraints require min_distance <= max_distance")
    if torch.any(pair_present & (pair_max <= 0)):
        raise ValueError(f"{name} pair distance max_distance must be positive")
    if torch.any(site_present & (site_max <= 0)):
        raise ValueError(f"{name} site distance max_distance must be positive")
    if torch.any(~pair_present & ((pair_min != 0) | (pair_max != 0))):
        raise ValueError(f"{name} pair distance bounds must be zero without pair_present")
    if torch.any(~site_present & (site_max != 0)):
        raise ValueError(f"{name} site_max_norm must be zero without site_present")
    if torch.any(torch.diagonal(pair_present, dim1=-2, dim2=-1)):
        raise ValueError(f"{name} pair distance constraints must not target a token itself")
    if not torch.equal(pair_present, pair_present.transpose(-1, -2)):
        raise ValueError(f"{name} pair distance presence must be symmetric")
    for channel, channel_name in ((pair_min, "pair_min_norm"), (pair_max, "pair_max_norm")):
        if not torch.equal(channel, channel.transpose(-1, -2)):
            raise ValueError(f"{name} pair distance {channel_name} must be symmetric")
    if torch.any(torch.diagonal(site_present, dim1=-2, dim2=-1)):
        raise ValueError(f"{name} site distance source and site tokens must be disjoint")
    if distance.shape[-2] > 0:
        active = site_present.any(dim=-2)
        lo = torch.where(site_present, site_max, torch.inf).amin(dim=-2)
        hi = torch.where(site_present, site_max, -torch.inf).amax(dim=-2)
        if torch.any(active & (lo != hi)):
            raise ValueError(f"{name} all sources of one site token must share one max_distance")
    return distance


def _tokens(indices, *, n_token: int, name: str) -> list[int]:
    if not indices:
        raise ConstraintInputError(f"{name} must select at least one token")
    out = []
    for i in indices:
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)):
            raise ConstraintInputError(f"{name} token indices must be integers")
        i = int(i)
        if i < 0 or i >= n_token:
            raise ConstraintInputError(f"{name} token index {i} is outside [0, {n_token})")
        out.append(i)
    return sorted(set(out))


def _bound(value, *, name: str, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ConstraintInputError(f"{name} must be a finite number")
    value = float(value)
    if (value < 0 if allow_zero else value <= 0) or value > MAX_DISTANCE_ANGSTROM:
        raise ConstraintInputError(f"{name} must lie within {'[0' if allow_zero else '(0'}, "
                                   f"{MAX_DISTANCE_ANGSTROM}] Å")
    return value


def build_distance_constraint_tensor(n_token: int, *, pair_constraints=(), site_constraints=()) -> torch.Tensor:
    """The canonical tensor from resolved token selections: pair = (left, right, min, max), site = (source, site, max)."""
    if isinstance(n_token, bool) or not isinstance(n_token, int) or n_token < 0:
        raise ConstraintInputError("n_token must be a non-negative integer")
    feature = torch.zeros((n_token, n_token, N_DISTANCE_CONSTRAINT_CHANNELS), dtype=torch.float32)
    pair_bounds: dict[tuple[int, int], tuple[float, float]] = {}
    for k, (left, right, lo, hi) in enumerate(pair_constraints):
        left = _tokens(left, n_token=n_token, name=f"pair_constraints[{k}].left")
        right = _tokens(right, n_token=n_token, name=f"pair_constraints[{k}].right")
        lo = _bound(lo, name="minDistance", allow_zero=True)
        hi = _bound(hi, name="maxDistance", allow_zero=False)
        if lo > hi:
            raise ConstraintInputError("minDistance must be less than or equal to maxDistance")
        for r in left:
            for c in right:
                for key in ((r, c), (c, r)):
                    old = pair_bounds.get(key)
                    m_lo, m_hi = (lo, hi) if old is None else (max(old[0], lo), min(old[1], hi))
                    if m_lo > m_hi:
                        raise ConstraintInputError("overlapping pair_distance constraints have an empty "
                                                   f"distance intersection for token pair {key}")
                    pair_bounds[key] = (m_lo, m_hi)
    for (r, c), (lo, hi) in pair_bounds.items():
        feature[r, c, 0] = 1.0
        feature[r, c, 1] = lo / MAX_DISTANCE_ANGSTROM
        feature[r, c, 2] = hi / MAX_DISTANCE_ANGSTROM
    claimed: set[int] = set()
    for k, (source, site, hi) in enumerate(site_constraints):
        source = _tokens(source, n_token=n_token, name=f"site_constraints[{k}].source")
        site = _tokens(site, n_token=n_token, name=f"site_constraints[{k}].site")
        overlap = sorted(set(source) & set(site))
        if overlap:
            raise ConstraintInputError("site_distance source and site selections must be disjoint; "
                                       f"overlapping token indices: {overlap}")
        repeated = sorted(claimed & set(site))
        if repeated:
            raise ConstraintInputError("one site token cannot belong to multiple independent site_distance "
                                       f"constraints; repeated token indices: {repeated}")
        claimed.update(site)
        hi = _bound(hi, name="maxDistance", allow_zero=False)
        s = torch.as_tensor(source, dtype=torch.long).unsqueeze(1)
        t = torch.as_tensor(site, dtype=torch.long).unsqueeze(0)
        feature[s, t, 3] = 1.0
        feature[s, t, 4] = hi / MAX_DISTANCE_ANGSTROM
    return validate_distance_constraint_tensor(feature)


def _select(t: AtomTable, atom_to_token: np.ndarray, selectors: Any, label: str) -> list[int]:
    """Token indices of the residues a selector list names (upstream ``_distance_constraint_tokens``)."""
    if not isinstance(selectors, list) or not selectors:
        raise ValueError(f"{label} must be a non-empty list of selectors.")
    tokens: set[int] = set()
    for sel in selectors:
        if not isinstance(sel, dict) or "entity" not in sel:
            raise ValueError(f"{label} selectors need an 'entity'.")
        mask = t.entity == _strict_int(sel["entity"], f"{label}.entity")
        if "copy" in sel:
            mask &= t.copy == _strict_int(sel["copy"], f"{label}.copy")
        if "positions" in sel:
            mask &= np.isin(t.res_id, [_strict_int(p, f"{label}.positions") for p in sel["positions"]])
        hit = np.unique(atom_to_token[mask])
        if hit.size == 0:
            raise ValueError(f"{label}: selector {sel} matches no residue.")
        tokens.update(int(x) for x in hit)
    return sorted(tokens)


def distance_constraint_feature(spec: Any, feats: dict, chains: list,
                                entities: list[list[str]] | None = None) -> torch.Tensor:
    """A ``distance_constraint`` block -> [N_token, N_token, 5] on tt-bio's token axis."""
    if not isinstance(spec, dict) or not spec or set(spec) - {"pair", "site"}:
        raise ValueError("distance_constraint must be an object with the keys pair and/or site.")
    t = AtomTable(feats, chains, entities)
    a2t = feats["atom_to_token_idx"].long().numpy()
    pairs = [(_select(t, a2t, e.get("left"), f"distance_constraint.pair[{i}].left"),
              _select(t, a2t, e.get("right"), f"distance_constraint.pair[{i}].right"),
              _strict_number(e.get("min_distance", 0.0), f"distance_constraint.pair[{i}].min_distance"),
              _strict_number(e.get("max_distance"), f"distance_constraint.pair[{i}].max_distance"))
             for i, e in enumerate(spec.get("pair", []))]
    sites = [(_select(t, a2t, e.get("source"), f"distance_constraint.site[{i}].source"),
              _select(t, a2t, e.get("site"), f"distance_constraint.site[{i}].site"),
              _strict_number(e.get("max_distance"), f"distance_constraint.site[{i}].max_distance"))
             for i, e in enumerate(spec.get("site", []))]
    return build_distance_constraint_tensor(int(feats["asym_id"].shape[0]),
                                            pair_constraints=pairs, site_constraints=sites)
