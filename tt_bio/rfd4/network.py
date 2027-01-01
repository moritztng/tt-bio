"""The flow network around the trunk: features in, model outputs out.

`tt_bio.rfd4.trunk` holds the part worth putting on a card, the 14 attention blocks and the 7
pair updates with their recycles, which is 99 % of a design's arithmetic. Everything around it
is one matmul deep and runs once per sampler step, not once per trunk pass:

    cond_factory + transition_c_1/2   time embeddings, CATH code, recycle_remaining -> [b, n, 256]
    init_repr_factory                 21 token features -> 897 -> [b, n, 768]
    pair_repr_builder                 10 pair features -> 107 -> [b, n, n, 384], AdaLN on z
    heads                             latents 32, CA 3, sequence 147, insertion bilinear

Those four are upstream's own modules, vendored under `tt_bio._vendor.rfd4_prep._cif`, so the
features the trunk reads are built by NVIDIA's code rather than a transcription of it. The pair
builder is the exception: its passes over a [b, n, n, 384] fp32 tensor grow as n^2 and are the
largest host cost of a long design, so on a card it is split into a per-design constant and a
per-step gather and built there (`tt_bio.rfd4.pair`). The rest is a few ms a step.

:class:`FlowNetwork` is the :class:`tt_bio.rfd4.sampler.Network` the sampler drives: one call per
step, it owns the recycle loop, and the trunk it calls is injected. Pass the device trunk for a
real design, or a host reference for a parity test on a machine with no card.
"""
from __future__ import annotations

import json
import logging
import pickle
import threading
import typing
import zipfile
from pathlib import Path
from typing import Any, Callable

import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode

from tt_bio._vendor.rfd4_prep._cif.nn_feature_factory import (
    Feature,
    register_feature_resolver,
    unregister_feature_resolver,
)

logger = logging.getLogger(__name__)

#: PEFT LoRA on the trunk's `to_qkv` and `to_out_node`: W = base + (alpha / r) B A.
LORA_ALPHA, LORA_RANK = 64, 32


def merge_lora(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fold PEFT LoRA adapters back into their base weights, under upstream's own key names.

    The released flow checkpoint keeps the trunk's q/k/v and output projections as a PEFT
    wrapped layer: `...to_qkv.base_layer.weight` plus `lora_A.default` / `lora_B.default`.
    Upstream loads them through PEFT, which computes `base + (alpha / r) B A` on the fly. We
    merge once at load, so what the trunk sees is one weight per projection.
    """
    scale = LORA_ALPHA / LORA_RANK
    merged, drop = {}, set()
    for key, value in state_dict.items():
        if ".lora_A.default.weight" not in key:
            continue
        stem = key[: -len(".lora_A.default.weight")]
        b = state_dict[f"{stem}.lora_B.default.weight"]
        base = state_dict[f"{stem}.base_layer.weight"]
        merged[f"{stem}.weight"] = base + scale * (b.double() @ value.double()).to(base.dtype)
        drop |= {key, f"{stem}.lora_B.default.weight", f"{stem}.base_layer.weight"}
        for suffix in ("bias",):  # the base layer's bias is unchanged by the adapter
            if f"{stem}.base_layer.{suffix}" in state_dict:
                merged[f"{stem}.{suffix}"] = state_dict[f"{stem}.base_layer.{suffix}"]
                drop.add(f"{stem}.base_layer.{suffix}")
    if not merged:
        return dict(state_dict)
    out = {k: v for k, v in state_dict.items() if k not in drop}
    out.update(merged)
    logger.debug("merged %d LoRA adapters", len(merged))
    return out


def merge_adapter(state_dict: dict[str, torch.Tensor], adapter: str | Path, *,
                  prefix: str = "nn.") -> dict[str, torch.Tensor]:
    """Fold a standalone PEFT LoRA adapter directory into ``state_dict``.

    ``adapter`` is a PEFT export: ``adapter_config.json`` (rank, alpha, target modules) beside
    ``adapter_model.safetensors``, whose keys are the wrapped module path plus ``lora_A``/``lora_B``
    and carry no model prefix, so ``prefix`` is prepended to reach the base weight.

    Merging the bundle's own ``adapter/`` onto its ``base/`` reproduces NVIDIA's merged
    ``model.safetensors`` on all 28 adapted projections to 3e-08 max absolute difference, which is
    fp32 rounding on weights of order 0.5.
    """
    from safetensors.torch import load_file

    adapter = Path(adapter).expanduser()
    config = json.loads((adapter / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    weights = load_file(str(adapter / "adapter_model.safetensors"))

    out = dict(state_dict)
    for key, a in weights.items():
        if not key.endswith(".lora_A.weight"):
            continue
        stem = key[: -len(".lora_A.weight")]
        b = weights[f"{stem}.lora_B.weight"]
        target = f"{prefix}{stem}.weight"
        if target not in out:
            raise KeyError(f"{adapter.name} adapts {stem}, which the checkpoint does not have "
                           f"as {target}")
        base = out[target]
        out[target] = base + scale * (b.double() @ a.double()).to(base.dtype)
    logger.info("merged %d LoRA adapters from %s", sum(k.endswith(".lora_A.weight") for k in weights),
                adapter)
    return out


# A `.ckpt` is a pickle, and a private one comes from outside, so it is read with `weights_only=True`.
# These are the classes the released and Lightning checkpoints pickle besides tensors: the omegaconf
# config and what it is made of. None of them imports, calls or evaluates anything by name on load.
# Do not add one that does.


def _plain_dict(*_factory) -> dict:
    """Stands in for `collections.defaultdict` (omegaconf's resolver cache): torch's safe unpickler
    allocates one but will not fill it."""
    return {}


_CKPT_GLOBALS = [dict, int, list, typing.Any, (_plain_dict, "collections.defaultdict"),
                 DictConfig, ListConfig, AnyNode, ContainerMetadata, Metadata]
# `safe_globals` edits a process-wide list and drops its entries on exit.
_CKPT_GLOBALS_LOCK = threading.Lock()


def _load_pickle(path: str | Path) -> dict:
    """A PyTorch checkpoint's top-level dict, refusing any file that could run code."""
    # CVE-2026-24747: before 2.10 a crafted file gets code execution through `weights_only=True`.
    if torch.__version__ < "2.10":
        raise RuntimeError(f"loading {path} needs torch>=2.10, this is {torch.__version__}")
    with _CKPT_GLOBALS_LOCK, torch.serialization.safe_globals(_CKPT_GLOBALS):
        try:
            blob = torch.load(str(path), map_location="cpu", weights_only=True,
                              mmap=zipfile.is_zipfile(path))
        except pickle.UnpicklingError:
            try:
                extra = sorted(torch.serialization.get_unsafe_globals_in_checkpoint(str(path)))
            except Exception:
                extra = []
            raise ValueError(
                f"refused to load {path}: it is not a plain checkpoint"
                + (f", it needs {', '.join(extra[:8])}" if extra else "")
            ) from None
    # Indexing an omegaconf container would resolve its `${...}` interpolations.
    if not isinstance(blob, dict):
        raise ValueError(f"{path} is not a valid PyTorch Lightning checkpoint dict")
    return blob


def load_checkpoint(path: str | Path, adapter: str | Path | None = None
                    ) -> tuple[dict[str, torch.Tensor], dict]:
    """`(state_dict, config)` from the released bundle, with the trunk's LoRA already merged.

    The bundle ships the same weights twice: `model.safetensors`, NVIDIA's own export with the
    adapters already folded in, and `flow_checkpoints/rfd4_proteina_flow-ema.ckpt`, the training
    checkpoint that still carries them. The export is preferred, because merging ourselves lands
    within one fp32 ULP of it on the 28 adapted projections and over 14 layers and 6 recycles that
    ULP grows into a 2.5e-7 difference in the model's output. Taking upstream's own numbers keeps
    a design bit-comparable with upstream's.

    `path` is the bundle directory or a checkpoint file; the config comes from the bundle's
    `config.json`, which is what upstream builds the model from. `adapter` names a PEFT LoRA
    directory to fold in on top, for a fine-tune of your own; the bundle's `base/` plus its
    `adapter/` is the released model itself, which is how that path is graded.
    """
    path = Path(path).expanduser()
    if path.is_dir():
        config = json.loads((path / "config.json").read_text())
        export = path / "model.safetensors"
        if export.is_file():
            from safetensors.torch import load_file

            state = load_file(str(export))
            return (state if adapter is None else merge_adapter(state, adapter)), config["config"]
        ckpt = path / "flow_checkpoints" / "rfd4_proteina_flow-ema.ckpt"
    else:
        ckpt = path
        config = json.loads((path.parent.parent / "config.json").read_text())
    weights = _load_pickle(ckpt)["state_dict"]
    if not isinstance(weights, dict):
        raise ValueError(f"{ckpt} has no state_dict of weights")
    state = merge_lora(weights)
    return (state if adapter is None else merge_adapter(state, adapter)), config["config"]


def _sub(state_dict: dict, prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}


_CKPT_SPLIT = "|"


def resolve_conditioning(conditioning, config: dict):
    """Resolve a ConditioningRegistry (or `module:factory` spec) against the RFD4 config dims."""
    if conditioning is None:
        return None
    from tt_bio.conditioning import ConditioningRegistry, ConditioningSpec, is_factory_spec, load_registry

    if isinstance(conditioning, ConditioningRegistry):
        reg = conditioning
    elif is_factory_spec(conditioning):
        # A factory can attach extractors and pre-built projectors; it builds its own registry.
        reg = load_registry(conditioning)
    else:
        # A YAML/JSON file, a mapping, or a ConditioningSpec: declarations only, so the
        # registry is built here with one zero-initialised projection per channel.
        spec = ConditioningSpec.from_any(conditioning)
        if spec is None:
            return None
        reg = spec.to_registry()
    if not len(reg):
        return None
    cfg = config["nn"]
    reg.resolve_dims(
        seq_dim=cfg["token_dim"],
        pair_dim=cfg["pair_repr_dim"],
        cond_dim=cfg["dim_cond"],
    )
    return reg


class _CustomConditionFeat(Feature):
    """Generic zero-default custom conditioning feature for PL `.ckpt` checkpoints.

    Reads `batch["cond"][self.name]` (or `batch[self.name]`) when present and active under
    `_cfg_active_channels`; emits exact zeros when unspecified, dropped in an unconditional CFG
    branch, or ablated via `--ablate-channels`.
    """

    def __init__(self, name: str, dim: int, mode: str = "seq"):
        super().__init__(dim=dim)
        self.name = name
        self.mode = mode

    def forward(self, batch: dict) -> torch.Tensor:
        mask = batch["padding_mask"]
        b, n = int(mask.shape[0]), int(mask.shape[1])
        device = mask.device
        dtype = torch.float32
        shape = (b, n, self.dim) if self.mode == "seq" else (b, n, n, self.dim)

        active = batch.get("_cfg_active_channels")
        if active is not None and self.name not in active:
            return torch.zeros(shape, device=device, dtype=dtype)

        cond_dict = batch.get("cond") or {}
        val = cond_dict.get(self.name)
        if val is None:
            val = batch.get(self.name)
        if val is None:
            return torch.zeros(shape, device=device, dtype=dtype)

        t = val if torch.is_tensor(val) else torch.as_tensor(val)
        t = t.to(device=device, dtype=dtype)
        if t.ndim == 0 or int(t.shape[-1]) != self.dim:
            raise ValueError(
                f"custom feature {self.name!r} expects trailing dim {self.dim}, got shape {tuple(t.shape)}"
            )
        if self.mode == "seq":
            if t.ndim == 1:
                return t.view(1, 1, self.dim).expand(b, n, self.dim).contiguous()
            if t.ndim == 2:
                if int(t.shape[0]) == b:
                    return t.view(b, 1, self.dim).expand(b, n, self.dim).contiguous()
                if int(t.shape[0]) == n:
                    return t.view(1, n, self.dim).expand(b, n, self.dim).contiguous()
                if int(t.shape[0]) == 1:
                    return t.view(1, 1, self.dim).expand(b, n, self.dim).contiguous()
            if t.ndim == 3 and int(t.shape[1]) == n:
                if int(t.shape[0]) == b:
                    return t.contiguous()
                if int(t.shape[0]) == 1:
                    return t.expand(b, n, self.dim).contiguous()
        else:
            if t.ndim == 1:
                return t.view(1, 1, 1, self.dim).expand(b, n, n, self.dim).contiguous()
            if t.ndim == 3 and int(t.shape[0]) == n and int(t.shape[1]) == n:
                return t.view(1, n, n, self.dim).expand(b, n, n, self.dim).contiguous()
            if t.ndim == 4 and int(t.shape[1]) == n and int(t.shape[2]) == n:
                if int(t.shape[0]) == b:
                    return t.contiguous()
                if int(t.shape[0]) == 1:
                    return t.expand(b, n, n, self.dim).contiguous()
        raise ValueError(
            f"custom feature {self.name!r} ({self.mode}) cannot broadcast shape {tuple(t.shape)} to {shape}"
        )


def _to_plain_container(obj: Any) -> Any:
    """Convert OmegaConf DictConfig/ListConfig (if present) to plain Python containers."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    from omegaconf import OmegaConf
    if OmegaConf.is_config(obj):
        return OmegaConf.to_container(obj, resolve=False)
    if isinstance(obj, dict):
        return {k: _to_plain_container(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_container(v) for v in obj]
    if hasattr(obj, "items"):
        return {k: _to_plain_container(v) for k, v in obj.items()}
    return obj


def _declared_channel_dims(conditioning: Any) -> dict[str, int]:
    """Extract `{channel_name: in_dim}` from any conditioning spec/path/dict/registry if supplied."""
    if conditioning is None:
        return {}
    from tt_bio.conditioning import ConditioningSpec

    spec = ConditioningSpec.from_any(conditioning)
    return dict(spec.dims) if spec is not None else {}


def _apply_pl_checkpoint(
    state_dict: dict[str, torch.Tensor],
    config: dict,
    ckpt_path: Path,
    *,
    conditioning=None,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], Any]:
    """Load a PyTorch Lightning `.ckpt` checkpoint (standalone EMA or full PL with SimpleEMA).

    Generically reads `hyper_parameters["cfg_exp"]["nn"]` to update feature lists and config,
    resolves any custom non-built-in features dynamically from `cfg_exp` + `linear_out.weight`
    shapes (plus optional `conditioning` spec dims), and keeps frozen `autoencoder.*` intact.
    """
    from tt_bio._vendor.rfd4_prep._cif.nn_feature_factory import FeatureFactory
    from tt_bio._vendor.rfd4_prep._cif.nn_modules_norm import set_norm_type

    blob = _load_pickle(ckpt_path)

    ckpt_sd = None
    used_ema = False
    if use_ema and isinstance(blob.get("callbacks"), dict):
        for cb in blob["callbacks"].values():
            if isinstance(cb, dict) and isinstance(cb.get("ema_state_dict"), dict) and cb["ema_state_dict"]:
                ckpt_sd = cb["ema_state_dict"]
                used_ema = True
                break
    if ckpt_sd is None:
        ckpt_sd = blob.get("state_dict")
    if not isinstance(ckpt_sd, dict) or not any(k.startswith("nn.") for k in ckpt_sd):
        raise ValueError(f"{ckpt_path} contains no 'nn.*' weights in state_dict or SimpleEMA callback")

    # Replace base `nn.*` cleanly (so unused base feature-creator keys don't linger); keep `autoencoder.*`.
    out_state = {k: v for k, v in state_dict.items() if not k.startswith("nn.")}
    n_nn = 0
    for k, v in ckpt_sd.items():
        if k.startswith("nn."):
            out_state[k] = v.to(dtype=torch.float32)
            n_nn += 1
        elif k.startswith("autoencoder.") and k not in out_state:
            out_state[k] = v.to(dtype=torch.float32)

    hp = blob.get("hyper_parameters") or {}
    cfg_exp = _to_plain_container(hp.get("cfg_exp")) if isinstance(hp, dict) else None
    nn_override = (cfg_exp.get("nn") if isinstance(cfg_exp, dict) else None) or {}
    nn_cfg = dict(config.get("nn") or {})
    if isinstance(nn_override, dict):
        nn_cfg.update(nn_override)

    # Infer latent_dim from the loaded head weight if present.
    if "nn.local_latents_linear.1.weight" in out_state:
        nn_cfg["latent_dim"] = int(out_state["nn.local_latents_linear.1.weight"].shape[0])
    else:
        nn_cfg.setdefault("latent_dim", config["autoencoder_config"]["nn_ae"]["latent_z_dim"])

    set_norm_type(nn_cfg.get("norm_type"))
    declared_dims = _declared_channel_dims(conditioning)
    custom_features: dict[str, dict[str, int]] = {"seq": {}, "pair": {}}

    factory_specs = [
        ("feats_seq", "seq", "nn.init_repr_factory.linear_out.weight"),
        ("feats_cond_seq", "seq", "nn.cond_factory.linear_out.weight"),
        ("feats_pair_repr", "pair", "nn.pair_repr_builder.init_repr_factory.linear_out.weight"),
        ("feats_pair_cond", "pair", "nn.pair_repr_builder.cond_factory.linear_out.weight"),
    ]
    ckpt_custom: set[str] = set()
    for feat_key, mode, weight_key in factory_specs:
        feats = list(nn_cfg.get(feat_key) or [])
        if not feats or weight_key not in out_state:
            continue
        target_dim = int(out_state[weight_key].shape[1])
        probe = FeatureFactory(feats=[], dim_feats_out=8, use_ln_out=False, mode=mode, **nn_cfg)
        known_dim = 0
        unknowns: list[str] = []
        for fname in feats:
            try:
                known_dim += int(probe.get_creator(fname, **nn_cfg).get_dim())
            except OSError:
                unknowns.append(fname)
        ckpt_custom.update(unknowns)
        if not unknowns:
            if known_dim != target_dim:
                raise ValueError(
                    f"PL checkpoint {ckpt_path.name}: {feat_key} built-in feature dim {known_dim} "
                    f"!= {weight_key} width {target_dim}"
                )
            continue
        remaining = target_dim - known_dim
        if remaining < len(unknowns):
            raise ValueError(
                f"PL checkpoint {ckpt_path.name}: {feat_key} has {len(unknowns)} custom features "
                f"but only {remaining} columns remaining in {weight_key} (total={target_dim}, known={known_dim})"
            )
        unresolved: list[str] = []
        used_declared = 0
        for fname in unknowns:
            if fname in declared_dims:
                d = int(declared_dims[fname])
                custom_features[mode][fname] = d
                used_declared += d
            elif fname in custom_features[mode]:
                used_declared += custom_features[mode][fname]
            else:
                unresolved.append(fname)
        leftover = remaining - used_declared
        if unresolved:
            if leftover < len(unresolved):
                raise ValueError(
                    f"PL checkpoint {ckpt_path.name}: declared dims for {feat_key} leave {leftover} cols "
                    f"for {len(unresolved)} unresolved custom features"
                )
            q, r = divmod(leftover, len(unresolved))
            for idx, fname in enumerate(unresolved):
                custom_features[mode][fname] = q + (1 if idx < r else 0)
        elif leftover != 0:
            raise ValueError(
                f"PL checkpoint {ckpt_path.name}: declared dims for {feat_key} sum to {used_declared}, "
                f"expected {remaining}"
            )

    # A cond spec that names a channel this checkpoint does not register must be refused, not
    # ignored. The adapter-safetensors branch below already compares the registry's channels with
    # the checkpoint's `cond.<channel>.*` keys and raises on any mismatch; a PL `.ckpt` carries its
    # channels as custom feature names instead, and had no such check. An undeclarable name simply
    # never matched a feature, so the spec was accepted, the design ran, it billed, and it came
    # back byte-identical to the unconditioned run with nothing to say the name was meaningless
    # (live: `__no_such_channel__`, job a706b23b9b00, 2026-12-30).
    if declared_dims:
        unregistered = sorted(set(declared_dims) - ckpt_custom)
        if unregistered:
            raise ValueError(
                f"PL checkpoint {ckpt_path.name}: cond spec declares channel(s) {unregistered} "
                f"that this checkpoint does not register; registered channels: "
                f"{sorted(ckpt_custom)}"
            )

    config["nn"] = nn_cfg
    if custom_features["seq"] or custom_features["pair"]:
        config["_custom_features"] = custom_features
    else:
        config.pop("_custom_features", None)

    logger.info(
        "loaded RFD4 PL checkpoint %s (nn=%d, ema=%s, custom_seq=%d, custom_pair=%d)",
        ckpt_path, n_nn, used_ema, len(custom_features["seq"]), len(custom_features["pair"]),
    )
    return out_state, None


def apply_training_checkpoint(
    state_dict: dict[str, torch.Tensor],
    config: dict,
    checkpoint: str | Path,
    *,
    conditioning=None,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], Any]:
    """Overlay a tt-bio RFD4 training checkpoint (`adapter-*.safetensors` or PL `.ckpt`) onto base weights.

    For `adapter-*.safetensors`: reads `master|*` (preferring `ema_shadow|*` when `use_ema=True`
    and present), maps `nn.*` and `glue.*` onto `state_dict["nn.*"]` while keeping frozen
    `autoencoder.*` untouched, and loads `cond.<channel>.<param>` into `conditioning`.

    For PyTorch Lightning `.ckpt` checkpoints: reads `SimpleEMA.ema_state_dict` (when `use_ema=True`
    and present) or `state_dict`, updates `config["nn"]` from `hyper_parameters["cfg_exp"]`, and
    registers generic custom feature slots for any non-built-in features.
    """
    from safetensors.torch import load_file

    ckpt_path = Path(checkpoint).expanduser()
    if ckpt_path.is_dir():
        found = sorted(ckpt_path.glob("adapter-*.safetensors"))
        if found:
            ckpt_path = found[-1]
        else:
            found_pl = sorted(ckpt_path.glob("*.ckpt"))
            if not found_pl:
                raise FileNotFoundError(
                    f"no training checkpoint (adapter-*.safetensors or *.ckpt) found in {ckpt_path}"
                )
            ckpt_path = found_pl[-1]
    elif not ckpt_path.is_file():
        raise FileNotFoundError(f"training checkpoint not found: {ckpt_path}")

    if ckpt_path.suffix.lower() in {".ckpt", ".pt", ".pth"}:
        return _apply_pl_checkpoint(
            state_dict, config, ckpt_path, conditioning=conditioning, use_ema=use_ema
        )

    blob = load_file(str(ckpt_path))
    master_prefix = f"master{_CKPT_SPLIT}"
    ema_prefix = f"ema_shadow{_CKPT_SPLIT}"
    master_names = sorted(k[len(master_prefix):] for k in blob if k.startswith(master_prefix))
    if not master_names:
        raise ValueError(
            f"{ckpt_path} is not a tt-bio training checkpoint (no 'master|*' tensors found)"
        )

    out_state = dict(state_dict)
    cond_tensors: dict[str, dict[str, torch.Tensor]] = {}
    unexpected: list[str] = []
    n_ema = 0
    n_nn = 0
    n_glue = 0

    for name in master_names:
        ema_key = f"{ema_prefix}{name}"
        if use_ema and ema_key in blob:
            tensor = blob[ema_key]
            n_ema += 1
        else:
            tensor = blob[f"{master_prefix}{name}"]

        if name.startswith("nn."):
            dst = name
            if dst not in out_state:
                raise KeyError(
                    f"training checkpoint key {name!r} is not present in the base RFD4 checkpoint"
                )
            if tuple(tensor.shape) != tuple(out_state[dst].shape):
                raise ValueError(
                    f"shape mismatch for {name!r}: checkpoint has {tuple(tensor.shape)}, "
                    f"base model expects {tuple(out_state[dst].shape)}"
                )
            out_state[dst] = tensor.to(dtype=torch.float32)
            n_nn += 1
        elif name.startswith("glue."):
            dst = "nn." + name[len("glue."):]
            if dst not in out_state:
                raise KeyError(
                    f"training checkpoint key {name!r} maps to {dst!r}, which is not in the "
                    f"base RFD4 checkpoint"
                )
            if tuple(tensor.shape) != tuple(out_state[dst].shape):
                raise ValueError(
                    f"shape mismatch for {name!r} ({dst!r}): checkpoint has {tuple(tensor.shape)}, "
                    f"base model expects {tuple(out_state[dst].shape)}"
                )
            out_state[dst] = tensor.to(dtype=torch.float32)
            n_glue += 1
        elif name.startswith("cond."):
            rest = name[len("cond."):]
            if "." not in rest:
                unexpected.append(name)
                continue
            ch_name, param_name = rest.split(".", 1)
            cond_tensors.setdefault(ch_name, {})[param_name] = tensor.to(dtype=torch.float32)
        else:
            unexpected.append(name)

    if unexpected:
        raise ValueError(
            f"unexpected parameter key(s) in training checkpoint {ckpt_path.name}: "
            f"{unexpected[:8]}" + (f" (+{len(unexpected) - 8} more)" if len(unexpected) > 8 else "")
        )

    cond_reg = resolve_conditioning(conditioning, config)
    if cond_tensors:
        if cond_reg is None:
            raise ValueError(
                f"training checkpoint {ckpt_path.name} contains custom conditioning channel(s) "
                f"{sorted(cond_tensors)}, but no conditioning registry / --cond-spec was provided"
            )
        have_ch = set(cond_tensors)
        want_ch = set(cond_reg.names)
        if have_ch != want_ch:
            raise ValueError(
                f"conditioning channel mismatch for {ckpt_path.name}: "
                f"missing {sorted(want_ch - have_ch)}, unexpected {sorted(have_ch - want_ch)}"
            )
        for ch_name in cond_reg.names:
            ch = cond_reg._channels[ch_name]
            expected_sd = ch.projector.state_dict()
            loaded_sd = cond_tensors[ch_name]
            if set(loaded_sd) != set(expected_sd):
                raise ValueError(
                    f"parameter mismatch for conditioning channel {ch_name!r}: "
                    f"missing {sorted(set(expected_sd) - set(loaded_sd))}, "
                    f"unexpected {sorted(set(loaded_sd) - set(expected_sd))}"
                )
            for pn, expected_t in expected_sd.items():
                if tuple(loaded_sd[pn].shape) != tuple(expected_t.shape):
                    raise ValueError(
                        f"shape mismatch for conditioning param 'cond.{ch_name}.{pn}': "
                        f"checkpoint has {tuple(loaded_sd[pn].shape)}, "
                        f"registry expects {tuple(expected_t.shape)}"
                    )
            ch.projector.load_state_dict(loaded_sd, strict=True)
            ch.projector.eval()
            ch.projector.requires_grad_(False)
    elif cond_reg is not None:
        raise ValueError(
            f"conditioning registry expects channel(s) {list(cond_reg.names)}, "
            f"but training checkpoint {ckpt_path.name} contains no 'cond.*' weights"
        )

    logger.info(
        "loaded RFD4 training checkpoint %s (nn=%d, glue=%d, cond_channels=%d, ema=%d)",
        ckpt_path, n_nn, n_glue, len(cond_tensors), n_ema,
    )
    return out_state, cond_reg


def merge_cond_values(batch: dict, cond_values: dict | None, conditioning=None) -> dict:
    """Attach user-supplied conditioning tensors/values to `batch` for inference."""
    if not cond_values:
        return batch
    out = dict(batch)
    cond_dict = dict(out.get("cond") or {})
    channels = getattr(conditioning, "_channels", {}) if conditioning is not None else {}
    unbatched_ndim = {"sequence": 2, "pair": 3, "global": 1}

    for key, val in cond_values.items():
        if torch.is_tensor(val):
            t = val.detach().clone()
        else:
            t = torch.as_tensor(val)
            if t.is_floating_point() or not t.dtype.is_signed:
                t = t.to(dtype=torch.float32)
        ch = channels.get(key)
        if ch is not None:
            want_unbatched = unbatched_ndim[ch.spec.kind]
            if t.ndim == want_unbatched and int(t.shape[-1]) == ch.spec.in_dim:
                t = t.unsqueeze(0)
        cond_dict[key] = t
        out[key] = t
    out["cond"] = cond_dict
    return out


def _names(keys, shown: int = 8) -> str:
    keys = sorted(keys)
    more = f" and {len(keys) - shown} more" if len(keys) > shown else ""
    return ", ".join(f"nn.{k}" for k in keys[:shown]) + more


class FlowGlue(torch.nn.Module):
    """Upstream's feature factories, conditioning transitions and heads, on the host in fp32.

    Built from the released config so the feature list is the checkpoint's, not a repo example's:
    the release is the 14-layer 768-wide net with `pair_repr_dim` 384, and its `feats_seq` is 21
    features wide. Norm type is set before the modules are built, as upstream does, because
    `make_norm` reads a module global.
    """

    def __init__(self, state_dict: dict, config: dict):
        super().__init__()
        from tt_bio._vendor.rfd4_prep._cif.nn_feature_factory import FeatureFactory
        from tt_bio._vendor.rfd4_prep._cif.nn_modules_norm import make_norm, set_norm_type
        from tt_bio._vendor.rfd4_prep._cif.nn_modules_pair_rep_initial import PairReprBuilder
        from tt_bio._vendor.rfd4_prep._cif.nn_modules_seq_transition_af3 import Transition

        cfg = dict(config["nn"])
        # The latent width is the autoencoder's, which is why upstream passes it in rather than
        # reading it off the nn config (`proteina.py:421`).
        cfg.setdefault("latent_dim", config["autoencoder_config"]["nn_ae"]["latent_z_dim"])
        set_norm_type(cfg.get("norm_type"))
        self.cfg = cfg
        token_dim, dim_cond = cfg["token_dim"], cfg["dim_cond"]

        custom_feats = config.get("_custom_features") or {}
        seq_custom = dict(custom_feats.get("seq") or {})
        pair_custom = dict(custom_feats.get("pair") or {})

        def _seq_resolver(fname: str, **_kw):
            if fname in seq_custom:
                return _CustomConditionFeat(fname, dim=seq_custom[fname], mode="seq")
            return None

        def _pair_resolver(fname: str, **_kw):
            if fname in pair_custom:
                return _CustomConditionFeat(fname, dim=pair_custom[fname], mode="pair")
            return None

        if seq_custom:
            register_feature_resolver("seq", _seq_resolver)
        if pair_custom:
            register_feature_resolver("pair", _pair_resolver)
        try:
            self.init_repr_factory = FeatureFactory(feats=cfg["feats_seq"], dim_feats_out=token_dim,
                                                    use_ln_out=False, mode="seq", **cfg)
            self.cond_factory = FeatureFactory(feats=cfg["feats_cond_seq"], dim_feats_out=dim_cond,
                                               use_ln_out=False, mode="seq", **cfg)
            self.condition_on_recycle_remaining = "recycle_remaining" in (cfg["feats_cond_seq"] or [])
            self.transition_c_1 = Transition(dim_cond, expansion_factor=2)
            self.transition_c_2 = Transition(dim_cond, expansion_factor=2)
            self.pair_repr_builder = PairReprBuilder(feats_repr=cfg["feats_pair_repr"],
                                                     feats_cond=cfg["feats_pair_cond"],
                                                     dim_feats_out=cfg["pair_repr_dim"],
                                                     dim_cond_pair=dim_cond, **cfg)
        finally:
            if seq_custom:
                unregister_feature_resolver("seq", _seq_resolver)
            if pair_custom:
                unregister_feature_resolver("pair", _pair_resolver)

        # Record custom feature slots for zero-overhead CFG branch deltas and ablations.
        self.custom_seq_slices: dict[str, tuple[_CustomConditionFeat, slice]] = {}
        col = 0
        for creator in getattr(self.init_repr_factory, "feat_creators", ()):
            d = int(creator.get_dim())
            if isinstance(creator, _CustomConditionFeat):
                self.custom_seq_slices[creator.name] = (creator, slice(col, col + d))
            col += d
        self.custom_cond_channels: tuple[str, ...] = tuple(
            c.name for c in getattr(self.cond_factory, "feat_creators", ())
            if isinstance(c, _CustomConditionFeat)
        )
        self.custom_pair_slices: dict[str, tuple[_CustomConditionFeat, slice]] = {}
        col = 0
        pair_init = getattr(self.pair_repr_builder, "init_repr_factory", None)
        for creator in getattr(pair_init, "feat_creators", ()):
            d = int(creator.get_dim())
            if isinstance(creator, _CustomConditionFeat):
                self.custom_pair_slices[creator.name] = (creator, slice(col, col + d))
            col += d
        self.custom_channel_names: tuple[str, ...] = tuple(dict.fromkeys(
            tuple(self.custom_seq_slices) + self.custom_cond_channels + tuple(self.custom_pair_slices)
        ))
        self.local_latents_linear = torch.nn.Sequential(
            make_norm(token_dim), torch.nn.Linear(token_dim, cfg["latent_dim"], bias=False))
        self.ca_linear = torch.nn.Sequential(
            make_norm(token_dim), torch.nn.Linear(token_dim, 3, bias=False))
        readout = cfg.get("sequence_readout") or {}
        self.sequence_readout_enabled = bool(readout.get("enabled", False))
        self.sequence_readout_detach = bool(readout.get("detach", True))
        if self.sequence_readout_enabled:
            self.sequence_readout = torch.nn.Sequential(
                make_norm(token_dim),
                torch.nn.Linear(token_dim, readout.get("num_classes", 147), bias=False))
        self.insertion_q_proj = torch.nn.Linear(token_dim, token_dim, bias=False)
        self.insertion_k_proj = torch.nn.Linear(token_dim, token_dim, bias=False)
        self._insertion_head_scale = token_dim ** -0.5

        # Non-strict because the trunk's weights share the `nn.` prefix; the two directions strict
        # would check are checked here and in `check_trunk_reads`. A head left at its init would
        # design plausible-looking output with no error.
        loaded = self.load_state_dict(_sub(state_dict, "nn."), strict=False)
        if loaded.missing_keys:
            raise KeyError(f"the checkpoint has no {_names(loaded.missing_keys)}")
        #: The `nn.` weights the glue does not own, every one of which the trunk must read.
        self.trunk_keys = frozenset(loaded.unexpected_keys)
        self.eval()
        self.requires_grad_(False)
        from .pair import PairSplit

        #: The pair builder split into what a design fixes and what a step moves, which is what lets
        #: the card build the pair (`tt_bio.rfd4.pair`). None for a config it does not cover.
        try:
            self.pair_split = PairSplit(self.pair_repr_builder)
        except ValueError as exc:
            logger.info("rfd4: the pair is built on the host: %s", exc)
            self.pair_split = None
        from .seq import SeqSplit

        #: `init_repr_factory` split the same way: 19 of its 21 features read the example and not
        #: the noisy state, so their projection is computed once a design (`tt_bio.rfd4.seq`).
        try:
            self.seq_split = SeqSplit(self.init_repr_factory)
        except ValueError as exc:
            logger.info("rfd4: the sequence features are rebuilt every step: %s", exc)
            self.seq_split = None

    def check_trunk_reads(self, reads) -> None:
        """Raise unless the trunk read exactly the `nn.` weights the glue left to it."""
        unread, shared = self.trunk_keys - set(reads), set(reads) - self.trunk_keys
        if unread or shared:
            raise ValueError("rfd4 weights: " + "; ".join(
                f"{what} {_names(keys)}" for what, keys in
                (("read by nothing:", unread), ("read by both the trunk and the heads:", shared)) if keys))

    # -- the three pieces a step needs, each called once per network call ------------------

    def conditioning(self, batch: dict, recycle_remaining: int | None, *,
                     active_channels: frozenset[str] | None = None) -> torch.Tensor:
        """`[b, n, dim_cond]`: time embeddings, CATH code and the remaining-pass count."""
        mask = batch["padding_mask"]
        inp = {**batch, "recycle_remaining": recycle_remaining}
        if active_channels is not None:
            inp["_cfg_active_channels"] = active_channels
        c = self.cond_factory(inp)
        return self.transition_c_2(self.transition_c_1(c, mask), mask)

    def custom_seq_delta(self, batch: dict, *, channels: tuple[str, ...]) -> torch.Tensor | None:
        """Linear contribution of active custom `feats_seq` channels to `s_init`."""
        if not self.custom_seq_slices or not channels:
            return None
        cond_dict = batch.get("cond") or {}
        active = [ch for ch in channels if ch in self.custom_seq_slices and (ch in cond_dict or ch in batch)]
        if not active:
            return None
        weight = self.init_repr_factory.linear_out.weight
        mask = batch["padding_mask"]
        inp = {**batch, "_cfg_active_channels": frozenset(active)}
        total = None
        for ch in active:
            creator, sl = self.custom_seq_slices[ch]
            part = torch.nn.functional.linear(creator(inp), weight[:, sl])
            total = part if total is None else (total + part)
        return total * mask[..., None] if total is not None else None

    def initial_states(self, batch: dict, pair_constant=None, modulation=None, seq_constant=None):
        """`(s_init, z_init)` for this step's noisy state. Given the design's `pair_split.constant`,
        `z_init` is the `PairInputs` the card builds the pair from instead of the host tensor;
        `modulation` is that step's AdaLN `(gamma, beta)` if already computed. `seq_constant` is the
        design's fixed sequence-feature projection (`tt_bio.rfd4.seq`), which leaves this step the
        two features that read the state instead of all 21."""
        mask = batch["padding_mask"]
        s_init = (self.init_repr_factory(batch) if seq_constant is None
                  else self.seq_split.s_init(batch, seq_constant)) * mask[..., None]
        if pair_constant is None:
            return s_init, self.pair_repr_builder(batch)
        return s_init, self.pair_split.inputs(batch, pair_constant, modulation)

    def heads(self, s, batch: dict, *, insertion: bool = True, sequence: bool = True,
              device_heads=None) -> dict[str, dict[str, object]]:
        """The four readouts. `emit_masks` decide which tokens a modality may move.

        The sampler reads the insertion logits from the final step alone (`sampler.SamplerOutput`),
        and sequence logits from the final step (and trajectory snapshot steps when requested), so
        `insertion=False` / `sequence=False` leave them out of steps whose output is only a state
        update.

        When ``s`` is a device tensor (not a ``torch.Tensor``) or ``device_heads`` is supplied,
        dispatches to :class:`tt_bio.rfd4.heads.DeviceHeads` on card; host ``torch.Tensor`` inputs
        execute the unchanged PyTorch path below."""
        if not isinstance(s, torch.Tensor):
            dh = device_heads if device_heads is not None else getattr(self, "_device_heads", None)
            if dh is None:
                raise TypeError(
                    "FlowGlue.heads received a device tensor without `device_heads` attached "
                    "(pass device_heads=... or attach glue._device_heads)")
            return dh(s, batch, insertion=insertion, sequence=sequence)
        from tt_bio._vendor.rfd4_prep._cif.model_masks import compute_flow_emit_masks

        emit = compute_flow_emit_masks(batch)
        param = self.cfg["output_parameterization"]
        out = {
            "bb_ca": {param["bb_ca"]: self.ca_linear(s) * emit["bb_ca"][..., None]},
            "local_latents": {param["local_latents"]:
                              self.local_latents_linear(s) * emit["local_latents"][..., None]},
        }
        if sequence and self.sequence_readout_enabled:
            seq_s = s.detach() if getattr(self, "sequence_readout_detach", True) else s
            out["sequence"] = {"logits": self.sequence_readout(seq_s) * batch["padding_mask"][..., None]}
        if insertion:
            ins_s = s.detach()
            q, k = self.insertion_q_proj(ins_s), self.insertion_k_proj(ins_s)
            out["insertion"] = {"logits": torch.bmm(q, k.transpose(1, 2)) * self._insertion_head_scale}
        return out


class FlowNetwork:
    """One network call per sampler step: features, the trunk at this step's recycle depth, heads.

    `trunk` is `(s_init, z_init, conds, mask) -> (s, z)`, where `conds` carries one conditioning
    tensor per recycle because upstream rebuilds it each cycle from the remaining-pass count. The
    device trunk (`tt_bio.rfd4.trunk.Trunk.run_bucketed`) and a host reference have the same shape,
    so a parity test and a real design run the same code around them. A trunk that also has
    `launch(...)` and `collect(pending)` is enqueued by :meth:`launch` and read by :meth:`collect`,
    which is what lets `sampler.run_lanes` keep the host busy while the card runs.

    The batch the glue reads is the featurized example (`tt_bio.rfd4.io.featurize`) with this
    step's noisy state written in, exactly as upstream's sampler writes `x_t` and `t` into the
    batch it hands the network.

    The conditioning (and, with the pair on the card, the pair AdaLN's modulation) reads only `t`,
    the CATH code and the remaining-pass count, never the state. Given the trajectory's `plan`
    (`sampler.step_plan`), :meth:`launch` computes the next step's while the card runs this one,
    and every lane of a call reads the same one: the same function on the same inputs, so the
    same tensors, computed off the critical path and once.
    """

    def __init__(self, glue: FlowGlue, trunk: Callable, batch: dict, *,
                 condition_on_recycle_remaining: bool = True, plan: list | None = None,
                 conditioning=None, cfg=None, max_branch_batch: int | None = None,
                 save_trajectory_every: int = 0, cond_b1: bool = False):
        self.glue = glue
        self.trunk = trunk
        self.batch = batch
        self.condition_on_recycle_remaining = condition_on_recycle_remaining
        self.cond_b1 = bool(cond_b1)
        self.conditioning = conditioning if (conditioning is not None and len(conditioning)) else None
        self._custom_channels = tuple(getattr(glue, "custom_channel_names", ()))
        all_cfg_names = tuple(dict.fromkeys(
            (self.conditioning.names if self.conditioning is not None else ())
            + self._custom_channels
        ))
        self.cfg_capable = bool(all_cfg_names)
        self.max_branch_batch = max_branch_batch
        if cfg is not None and not cfg.is_default:
            if not all_cfg_names:
                raise ValueError(
                    "CFG (guidance_w != 1.0, cfg_weights, or ablate_channels) requires a conditioned "
                    "checkpoint (--checkpoint with --cond-spec / conditioning)."
                )
            self._cfg_branches, self._cfg_weights = cfg.resolve_branches(all_cfg_names)
        else:
            self._cfg_branches = (all_cfg_names,) if all_cfg_names else ((),)
            self._cfg_weights = ()
        self.passes = 0
        #: A trunk with `builds_pair` builds z_init on the card; the host then only computes the
        #: design's constant pair projection, once (`tt_bio.rfd4.pair`).
        self.pair_on_card = bool(getattr(trunk, "builds_pair", False)) and glue.pair_split is not None
        self._pair_constant = None
        #: The design's fixed sequence-feature projection, per lane width (`tt_bio.rfd4.seq`).
        self._seq_constant: dict = {}
        self.plan = plan
        self.save_trajectory_every = int(save_trajectory_every)
        self._conditioned: dict = {}
        self._like = None
        #: A `heads.DeviceHeads` runs the heads on the card, on s before it is read back, and
        #: only their outputs come down. Pays where the host heads sit between trunk calls (one
        #: lane, or chunks); with lanes they already run under the next lane's trunk. Needs a
        #: trunk whose `collect` takes a readout.
        self.device_heads = None
        self._head_masks: dict = {}
        self._head_emit_host: dict = {}

    def __call__(self, x_t: dict[str, Any], t: dict[str, float], *, recycle_depth: int,
                 step: int) -> dict[str, dict[str, Any]]:
        return self.finish(self.launch(self.prepare(x_t, t, recycle_depth=recycle_depth, step=step)))

    def _pack_cfg_group(
        self,
        branches: tuple[tuple[str, ...], ...],
        batch: dict,
        s_base: torch.Tensor,
        z_base,
        conds_base: list[torch.Tensor],
        mask_base: torch.Tensor,
        depth: int,
    ):
        """Pack multiple CFG branches along batch dim 0, reusing all base projections."""
        from .pair import PairInputs

        n_br = len(branches)
        b = int(s_base.shape[0])
        mask = batch["padding_mask"]
        s_packed = s_base.repeat(n_br, 1, 1)
        conds_packed = [c.repeat(n_br, 1, 1) for c in conds_base]
        mask_packed = mask_base.repeat(n_br, 1)

        any_pair = self.conditioning is not None and any(
            br and self.conditioning.has_target("pair", channels=br) for br in branches
        )
        if self.pair_on_card:
            # `rfd4_pair_init` on the card leaves `bins`/`scale` empty and carries `coords`/`mask`
            # instead, so every branch of a CFG group has to pack whichever pair the step actually
            # holds. Packing only `bins`/`scale` dropped the coords the card needs and crashed on
            # the None the fast path puts there.
            def _rep(t, *dims):
                return None if t is None else t.repeat(n_br, *dims)

            delta_packed = None
            if any_pair:
                n_tok = int((z_base.bins if z_base.bins is not None else z_base.coords).shape[1])
                p_dim = int(z_base.gamma.shape[-1])
                delta_packed = torch.zeros((n_br * b, n_tok, n_tok, p_dim), dtype=torch.float32)
            z_packed = PairInputs(
                constant=z_base.constant,
                bins=_rep(z_base.bins, 1, 1),
                scale=_rep(z_base.scale, 1, 1),
                gamma=z_base.gamma.repeat(n_br, 1),
                beta=z_base.beta.repeat(n_br, 1),
                delta=delta_packed,
                coords=_rep(z_base.coords, 1, 1),
                mask=_rep(z_base.mask, 1),
            )
        else:
            z_packed = z_base.repeat(n_br, 1, 1, 1)

        custom_cond_set = set(getattr(self.glue, "custom_cond_channels", ()))
        cond_present = set((batch.get("cond") or {}).keys()) | set(batch.keys())
        condition_recycle = self.condition_on_recycle_remaining and self.glue.condition_on_recycle_remaining
        seq_len = int(s_base.shape[1])

        for bi, br in enumerate(branches):
            if not br:
                continue
            sl = slice(bi * b, (bi + 1) * b)
            if self.conditioning is not None:
                if self.conditioning.has_target("seq", channels=br):
                    ds = self.conditioning.delta_sequence(batch, seq_len=seq_len, mask=mask, channels=br)
                    s_packed[sl] = s_packed[sl] + ds.to(dtype=s_packed.dtype, device=s_packed.device)
                if self.conditioning.has_target("cond", channels=br):
                    dc = self.conditioning.delta_cond(batch, seq_len=seq_len, mask=mask, channels=br)
                    for c_p in conds_packed:
                        c_p[sl] = c_p[sl] + dc.to(dtype=c_p.dtype, device=c_p.device)
                if self.conditioning.has_target("pair", channels=br):
                    dp = self.conditioning.delta_pair(batch, mask=mask, channels=br)
                    if self.pair_on_card:
                        z_packed.delta[sl] = dp.to(dtype=z_packed.delta.dtype, device=z_packed.delta.device)
                    else:
                        z_packed[sl] = z_packed[sl] + dp.to(dtype=z_packed.dtype, device=z_packed.device)
            if self._custom_channels:
                ds_custom = self.glue.custom_seq_delta(batch, channels=br)
                if ds_custom is not None:
                    s_packed[sl] = s_packed[sl] + ds_custom.to(dtype=s_packed.dtype, device=s_packed.device)
                if custom_cond_set and (set(br) & custom_cond_set & cond_present):
                    br_set = frozenset(br)
                    c0 = self.glue.conditioning(batch, None, active_channels=br_set)
                    conds_packed[0][sl] = c0.to(dtype=conds_packed[0].dtype, device=conds_packed[0].device)
                    for cycle in range(1, depth):
                        cc = (self.glue.conditioning(batch, depth - cycle - 1, active_channels=br_set)
                              if condition_recycle else c0)
                        conds_packed[cycle][sl] = cc.to(dtype=conds_packed[cycle].dtype, device=conds_packed[cycle].device)

        return s_packed, z_packed, conds_packed, mask_packed

    # The call in four stages, for `sampler.run_lanes`: the host builds the trunk's inputs, the
    # trunk is enqueued, s is read back, and the heads run on it.

    def prepare(self, x_t: dict[str, Any], t: dict[str, float], *, recycle_depth: int, step: int):
        n_designs = next(iter(x_t.values())).shape[0]
        batch = self._step_batch(t, n_designs)
        batch["x_t"] = dict(x_t)

        depth = max(1, int(recycle_depth))
        self._like = x_t["bb_ca"].new_zeros((n_designs, 0, 3))
        conds, modulation = self._conditioning(t, depth, n_designs)
        base_batch = {**batch, "_cfg_active_channels": frozenset()} if self._custom_channels else batch
        with torch.no_grad():
            if self.pair_on_card and self._pair_constant is None:
                self._pair_constant = self.glue.pair_split.constant(self.batch)
            if self.glue.seq_split is not None and n_designs not in self._seq_constant:
                # Lanes of a call can differ in width, so the fixed projection is kept per width.
                self._seq_constant[n_designs] = self.glue.seq_split.constant(base_batch)
            s_init, z_init = self.glue.initial_states(base_batch, self._pair_constant, modulation,
                                                      self._seq_constant.get(n_designs))
            mask_f = batch["padding_mask"].float()
            if len(self._cfg_branches) == 1:
                active = self._cfg_branches[0]
                if self.conditioning is not None and active:
                    mask = batch["padding_mask"]
                    s_init = self.conditioning.apply_sequence(s_init, batch, mask=mask, channels=active)
                    if self.conditioning.has_target("cond", channels=active):
                        conds = [self.conditioning.apply_cond(c, batch, mask=mask, channels=active) for c in conds]
                    if self.conditioning.has_target("pair", channels=active):
                        if self.pair_on_card:
                            z_init.delta = self.conditioning.delta_pair(batch, mask=mask, channels=active)
                        else:
                            z_init = self.conditioning.apply_pair(z_init, batch, mask=mask, channels=active)
                if self._custom_channels and active:
                    ds_custom = self.glue.custom_seq_delta(batch, channels=active)
                    if ds_custom is not None:
                        s_init = s_init + ds_custom.to(dtype=s_init.dtype, device=s_init.device)
                    custom_cond_set = set(getattr(self.glue, "custom_cond_channels", ()))
                    cond_present = set((batch.get("cond") or {}).keys()) | set(batch.keys())
                    if custom_cond_set and (set(active) & custom_cond_set & cond_present):
                        br_set = frozenset(active)
                        condition_recycle = (self.condition_on_recycle_remaining
                                             and self.glue.condition_on_recycle_remaining)
                        c0 = self.glue.conditioning(batch, None, active_channels=br_set)
                        conds = [c0] + [
                            (self.glue.conditioning(batch, depth - cycle - 1, active_channels=br_set)
                             if condition_recycle else c0)
                            for cycle in range(1, depth)
                        ]
                return batch, depth, step, (s_init, z_init, conds, mask_f)

            # Multi-branch CFG: pack branches along batch dim 0, sharing base projections and PairConstant.
            n_br = len(self._cfg_branches)
            if self.max_branch_batch is None or n_br * n_designs <= self.max_branch_batch:
                group_size = n_br
            else:
                group_size = max(1, int(self.max_branch_batch) // n_designs)
            groups = []
            for start in range(0, n_br, group_size):
                sub_br = self._cfg_branches[start:start + group_size]
                groups.append(self._pack_cfg_group(sub_br, batch, s_init, z_init, conds, mask_f, depth))
            return batch, depth, step, ("_cfg_groups", groups, dict(x_t), dict(t), n_designs)

    def launch(self, prepared):
        """Start the trunk. A trunk with a `launch` only enqueues here; a plain callable runs.
        Then, while the card works, the next step's conditioning."""
        batch, depth, step, inputs = prepared
        launch = getattr(self.trunk, "launch", None)
        if isinstance(inputs, tuple) and inputs and inputs[0] == "_cfg_groups":
            _, groups, x_t, t, n_designs = inputs
            done_groups = []
            for gi, grp in enumerate(groups):
                is_last = gi == len(groups) - 1
                if is_last:
                    pending = launch(*grp) if launch else self.trunk(*grp)
                else:
                    p = launch(*grp) if launch else self.trunk(*grp)
                    done_groups.append(self._collect_one(p, batch, step, int(grp[0].shape[0])))
                    self.passes += depth
            if self.plan is not None and step + 1 < len(self.plan) and self._like is not None:
                t_next, depth_next = self.plan[step + 1]
                self._conditioning(t_next, max(1, int(depth_next)), n_designs)
            return batch, depth, step, ("_cfg_pending", done_groups, pending, int(groups[-1][0].shape[0]), x_t, t, n_designs)

        pending = launch(*inputs) if launch else self.trunk(*inputs)
        if self.plan is not None and step + 1 < len(self.plan) and self._like is not None:
            t_next, depth_next = self.plan[step + 1]
            self._conditioning(t_next, max(1, int(depth_next)), inputs[0].shape[0])
        return batch, depth, step, pending

    def _step_batch(self, t: dict[str, float], n_designs: int) -> dict:
        batch = dict(self.batch)
        batch["t"] = {mode: torch.full((n_designs,), float(value)) for mode, value in t.items()}
        return _broadcast_batch(batch, n_designs)

    def _conditioning(self, t: dict[str, float], depth: int, n_designs: int):
        """`(conds, modulation)` for a step at `t` and `depth`, `n_designs` wide: one conditioning
        tensor per recycle, and the pair AdaLN's `(gamma, beta)` when the card builds the pair."""
        like = self._like.new_zeros((n_designs, 0, 3))  # lanes of a call can differ in width
        key = (n_designs, depth, like.dtype, like.device, tuple(sorted((m, float(v)) for m, v in t.items())))
        hit = self._conditioned.pop(key, None)
        if hit is None:
            b1 = self.cond_b1 and n_designs > 1 and _batch_is_b1(self.batch)
            b_run = 1 if b1 else n_designs
            batch = self._step_batch(t, b_run)
            # No state: the remaining-pass feature takes only its dtype and device from x_t, and a
            # feature that read the state itself would fail on the empty stand-in, not differ.
            batch["x_t"] = {"bb_ca": like[:b_run]}
            condition = self.condition_on_recycle_remaining and self.glue.condition_on_recycle_remaining
            with torch.no_grad():
                if self._custom_channels:
                    base_active = frozenset()
                    conds = [self.glue.conditioning(batch, None, active_channels=base_active)]
                    for cycle in range(1, depth):
                        conds.append(self.glue.conditioning(batch, depth - cycle - 1, active_channels=base_active)
                                     if condition else conds[0])
                else:
                    conds = [self.glue.conditioning(batch, None)]
                    for cycle in range(1, depth):
                        conds.append(self.glue.conditioning(batch, depth - cycle - 1) if condition
                                     else conds[0])
                modulation = self.glue.pair_split.modulation(batch) if self.pair_on_card else None
            if b1:
                conds = [c.expand(n_designs, *c.shape[1:]) for c in conds]
                if modulation is not None:
                    modulation = (
                        modulation[0].expand(n_designs, *modulation[0].shape[1:]),
                        modulation[1].expand(n_designs, *modulation[1].shape[1:]),
                    )
            hit = conds, modulation
        self._conditioned[key] = hit  # most recent last; a few steps of lanes, never the whole plan
        while len(self._conditioned) > 8:
            self._conditioned.pop(next(iter(self._conditioned)))
        return hit

    def finish(self, launched) -> dict[str, dict[str, Any]]:
        return self.complete(self.collect(launched))

    def _collect_one(self, pending, batch: dict, step: int, n_rows: int):
        if not hasattr(self.trunk, "collect"):
            s, _z = pending
        elif self.device_heads is not None:
            b_cur = int(batch["padding_mask"].shape[0])
            b_exp = _repeat_batch(batch, n_rows // b_cur) if b_cur != n_rows else batch
            s, _z = self.trunk.collect(pending, lambda s_out, n: self._card_heads(s_out, n, b_exp, step))
        else:
            s, _z = self.trunk.collect(pending)
        return s

    def collect(self, launched):
        """Wait for the trunk and read s back. The card is free from here on."""
        batch, depth, step, pending = launched
        if isinstance(pending, tuple) and pending and pending[0] == "_cfg_pending":
            _, done_groups, last_pending, last_rows, x_t, t, n_designs = pending
            last_s = self._collect_one(last_pending, batch, step, last_rows)
            self.passes += depth
            return ("_cfg_collected", [*done_groups, last_s], x_t, t, n_designs), batch, step
        s = self._collect_one(pending, batch, step, int(batch["padding_mask"].shape[0]))
        self.passes += depth
        return s, batch, step

    def _card_heads(self, s_out, n: int, batch: dict, step: int) -> dict[str, dict[str, Any]]:
        """`FlowGlue.heads` on the trunk's s while it is still on the card, read back."""
        from .. import ops

        dh = self.device_heads
        keep_ins = self.keeps_insertion(step)
        keep_seq = self.keeps_sequence(step)
        if not ops.taping() and getattr(dh, "_ca_ll_hi", None) is not None and hasattr(dh, "call_host"):
            hkey = (int(s_out.shape[0]), n)
            masks_h = self._head_emit_host.get(hkey)
            if masks_h is None:
                from tt_bio._vendor.rfd4_prep._cif.model_masks import compute_flow_emit_masks

                emit = compute_flow_emit_masks(batch)
                masks_h = (
                    torch.as_tensor(emit["bb_ca"], dtype=torch.float32)[..., None],
                    torch.as_tensor(emit["local_latents"], dtype=torch.float32)[..., None],
                    torch.as_tensor(batch["padding_mask"], dtype=torch.float32)[..., None],
                )
                self._head_emit_host[hkey] = masks_h
            return dh.call_host(s_out, n, masks_h[0], masks_h[1], masks_h[2],
                                insertion=keep_ins, sequence=keep_seq)
        import ttnn

        from ..tenstorrent import download
        key = (int(s_out.shape[0]), int(s_out.shape[1]))
        if key not in self._head_masks:  # the emit masks read the features only, never the state
            self._head_masks[key] = dh._upload_masks(batch, key[1])
        out = dh(s_out, batch, insertion=keep_ins, sequence=keep_seq, masks_dev=self._head_masks[key])
        host = {}
        for head, fields in out.items():
            host[head] = {}
            for name, t in fields.items():
                h = download(t)
                host[head][name] = h[:, :n, :n] if head == "insertion" else h[:, :n]
                ttnn.deallocate(t)
        return host

    def complete(self, collected) -> dict[str, dict[str, Any]]:
        """The heads on a collected s, host work `sampler.run_lanes` runs under the next lane's trunk."""
        s, batch, step = collected
        if isinstance(s, tuple) and s and s[0] == "_cfg_collected":
            from .sampler import combine_cfg_outputs

            _, group_outs, x_t, t, n_designs = s
            branch_outs: list[dict[str, dict[str, Any]]] = []
            with torch.no_grad():
                for g_s in group_outs:
                    if torch.is_tensor(g_s):
                        n_rows = int(g_s.shape[0])
                        b_cur = int(batch["padding_mask"].shape[0])
                        b_exp = _repeat_batch(batch, n_rows // b_cur) if b_cur != n_rows else batch
                        hkw = {"insertion": self.keeps_insertion(step)}
                        if not self.keeps_sequence(step):
                            hkw["sequence"] = False
                        g_out = self.glue.heads(g_s, b_exp, **hkw)
                    else:
                        g_out = g_s
                    n_sub = int(next(iter(next(iter(g_out.values())).values())).shape[0]) // n_designs
                    for bi in range(n_sub):
                        sl = slice(bi * n_designs, (bi + 1) * n_designs)
                        branch_outs.append({
                            head: {k: v[sl] for k, v in fields.items()}
                            for head, fields in g_out.items()
                        })
            return combine_cfg_outputs(branch_outs, self._cfg_weights, x_t, t)
        if not torch.is_tensor(s):  # the card ran them (`device_heads`)
            return s
        with torch.no_grad():
            hkw = {"insertion": self.keeps_insertion(step)}
            if not self.keeps_sequence(step):
                hkw["sequence"] = False
            return self.glue.heads(s, batch, **hkw)

    def release(self) -> None:
        """Free the emit masks the card's heads read; the heads' weights belong to the engine."""
        self._head_emit_host.clear()
        if not self._head_masks:
            return
        import ttnn

        for masks in self._head_masks.values():
            for t in masks:
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
        self._head_masks.clear()

    def keeps_insertion(self, step: int) -> bool:
        """Whether this step's insertion logits can still be read. The sampler keeps them from its
        last step only, so with a plan every earlier step skips a [tokens, tokens] bilinear map:
        5.05 ms a step at 620 tokens, 0.298 s of a design's 0.303 s (`perf/rfd4/heads/cost.py`).
        Without a plan the network cannot know which step is last and computes every readout."""
        return self.plan is None or step >= len(self.plan) - 1

    def keeps_sequence(self, step: int) -> bool:
        """Whether this step's sequence logits can still be read. The sampler keeps them from its
        last step and any trajectory snapshot step (`save_trajectory_every`), so earlier steps skip
        the [b, n, 768 -> 147] fp32 readout and its PCIe download."""
        if self.plan is None or step >= len(self.plan) - 1:
            return True
        return self.save_trajectory_every > 0 and step % self.save_trajectory_every == 0


def _repeat_batch(batch: dict, repeats: int) -> dict:
    """Repeat a batch of `n_designs` along axis 0 for `repeats` packed CFG branches."""
    if repeats <= 1:
        return batch
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dim() > 0:
            if value.shape[0] == 1:
                out[key] = value.expand(repeats, *value.shape[1:])
            else:
                out[key] = value.repeat(repeats, *([1] * (value.dim() - 1)))
        elif isinstance(value, dict):
            out[key] = _repeat_batch(value, repeats)
        else:
            out[key] = value
    return out


def _batch_is_b1(batch: dict) -> bool:
    """True when every batched tensor in `batch` (including nested dicts) has leading dim 1."""
    for value in batch.values():
        if torch.is_tensor(value):
            if value.dim() > 0 and value.shape[0] != 1:
                return False
        elif isinstance(value, dict):
            if not _batch_is_b1(value):
                return False
    return True


def _broadcast_batch(batch: dict, n_designs: int) -> dict:
    """Give every batched tensor the design axis the sampler runs at.

    `featurize` returns one example with a leading axis of 1. A batch of designs shares that one
    input: the conditions, the contig and the target are the same, only the noise differs. So the
    features are expanded, not recomputed, which is also what upstream's dataloader does with
    `num_replicates`.
    """
    if n_designs == 1:
        return batch
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == 1:
            out[key] = value.expand(n_designs, *value.shape[1:])
        elif isinstance(value, dict):
            out[key] = _broadcast_batch(value, n_designs)
        else:
            out[key] = value
    return out
