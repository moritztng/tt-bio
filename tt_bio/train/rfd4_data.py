"""The RFD4-Proteina training batch: live PyTorch DataLoader bridge, frozen AE encode, and .npz replay.

Supports two input modes through one contract:

1. **Live PyTorch ``DataLoader`` / batch iterator** (:class:`RFD4BatchBridge`, alias
   :class:`PyTorchBatchAdapter`): accepts any standard PyTorch ``DataLoader`` or Python iterable
   yielding batch dicts of tensors or numpy arrays. Consumes either precomputed latents
   (``local_latents`` / ``z_latent``) or raw structure inputs encoded on-the-fly by the frozen RFD4
   autoencoder (:class:`FrozenAEEncoder`, cached once with ``torch.no_grad()``). Samples noise
   (``eps``), flow-matching times (``t``), stochastic centering offsets, and recycle depth
   (``n_recycle``) dynamically from a step-indexed seeded generator (bit-exact across resume).
2. **Pre-dumped ``.npz`` replay** (:func:`load_batch`, :func:`load`): 100% backward-compatible with
   upstream parity fixtures (``perf/r4t/loss_parity_reference.py`` and ``rfd4_train_16.npz``).

Zero silent zero-fills: missing required keys, wrong shapes, non-finite values, or missing AE
encoder / latents raise actionable ``KeyError`` or ``ValueError`` messages naming the exact key,
expected shape, and fix.
"""

from __future__ import annotations

import importlib
import json
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "FIXTURE",
    "FIXTURE_KEYS",
    "LATENT_PLACEHOLDER",
    "REQUIRED_BATCH_KEYS",
    "AE_ENCODER_KEYS",
    "load",
    "clean_samples",
    "load_batch",
    "validate_raw_batch",
    "validate_loader_spec",
    "load_dataloader_factory",
    "FrozenAEEncoder",
    "RFD4BatchBridge",
    "PyTorchBatchAdapter",
    "MetricsLogger",
]

#: Shipped with the package; see `perf/r4t/build_fixture.py` for how it was built.
FIXTURE = Path(__file__).with_name("fixtures") / "rfd4_train_16.npz"

#: Exactly what the objective, the featuriser and the parity harness read, in upstream's own
#: names (`datapipes/schema/proteina.py::SPECS`, plus `padding_mask` from the collate).
FIXTURE_KEYS = (
    "padding_mask", "is_in_context_conditioning", "supports_local_latent", "is_resolved_mask",
    "coord_cond_mask", "molecule_iid", "chain_iid", "residue_type", "token_type",
    "insertion_source_idx", "tetrahedral_vertices", "loss_weight",
    "condition_sequence_1_residue", "coords", "atom37_mask",
)

#: The release autoencoder's latent width (`hero_pretrain.yaml` -> AE checkpoint, 32).
LATENT_PLACEHOLDER = 32

#: Required per-example keys and their trailing shapes after `(B, N)`.
REQUIRED_BATCH_KEYS: Dict[str, Tuple[int, ...]] = {
    "padding_mask": (),
    "is_in_context_conditioning": (),
    "supports_local_latent": (),
    "is_resolved_mask": (),
    "molecule_iid": (),
    "chain_iid": (),
    "residue_type": (),
    "token_type": (),
    "tetrahedral_vertices": (4,),
}

#: Extra keys required when running the frozen RFD4 autoencoder `encode()` on-the-fly.
AE_ENCODER_KEYS: Dict[str, Tuple[int, ...]] = {
    "atom37_mask": (37,),
    "incident_bond_type_counts": (37, 10),
    "ground_truth_element": (37,),
    "charge": (37,),
}


def load(path=FIXTURE) -> dict:
    """The fixture as a batch dict: upstream's keys, plus ``exploration_k`` and the ids."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Build it with `DATA_PATH=<dir> perf/r4t/build_fixture.py "
            f"--out {path}` in an environment that has upstream RFD4-Proteina and its "
            f"test_dataset (scripts/download_assets.sh --with-test-dataset)")
    with np.load(path, allow_pickle=False) as z:
        batch = {k: z[k] for k in z.files}
    batch["exploration_k"] = int(batch["exploration_k"])
    return batch


def clean_samples(batch: dict, encode: Optional[Callable] = None,
                  latent_dim: int = LATENT_PLACEHOLDER) -> dict:
    """``x_1`` per modality: the CA trace in nm, and the frozen AE's latents.

    ``encode`` is the autoencoder's ``encode(batch) -> [b, n, latent]``. Without it the latent
    modality cannot be built and this refuses, because training against zeros instead is a
    silently different objective (LESSONS-OF3T T1: never substitute a zero for a value you do
    not have).
    """
    ca = np.asarray(batch["coords"], np.float64)[:, :, 1, :] / 10.0
    if encode is None:
        raise KeyError(
            "local_latents is the frozen autoencoder's encode(batch)['z_latent'] and no "
            "encoder was given. Pass encode=<ae.encode>; the fixture cannot carry the latents "
            "because they are a function of the AE checkpoint, and zeros are a different "
            "training target rather than a missing one")
    z = np.asarray(encode(batch), np.float64)
    if z.shape[:2] != ca.shape[:2] or z.shape[-1] != latent_dim:
        raise ValueError(f"encoder returned {z.shape}, expected {ca.shape[:2] + (latent_dim,)}")
    return {"bb_ca": ca, "local_latents": z}


def load_batch(path, dtype=None):
    """A dumped `batch<NN>.npz` back into the dict `call_nn` receives, with `in/a/b` unflattened.

    `strict_feats` is set: the feature factory fills a MISSING feature with a silent zero default
    unless it is on (`nn/feature_factory.py:196`), and a replay that quietly lost a key must raise
    rather than train against zeros (LESSONS-OF3T T1). It does NOT cover every feature: upstream's
    `chirality` and `charge` features fall back to zeros with only a warning whatever the flag says,
    so losing either key is caught only by the outputs moving, on a batch where it is non-zero
    (chirality: 2plh alone in this set). `replay --drop chirality` on that batch is the control. It is not in the dump because it is a flag,
    not data; neither is `example_id_batch`, which only names the example in an error message.
    """
    import torch
    z = np.load(path, allow_pickle=False)
    batch = {}
    for key in z.files:
        if key.startswith("cond/"):
            v = torch.as_tensor(z[key])
            if dtype is not None and v.is_floating_point():
                v = v.to(dtype)
            batch.setdefault("cond", {})[key[5:]] = v
            continue
        if not key.startswith("in/"):
            continue
        parts = key[3:].split("/")
        v = torch.as_tensor(z[key])
        if dtype is not None and v.is_floating_point():
            v = v.to(dtype)
        d = batch
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    batch["strict_feats"] = True
    meta = {"depth": int(z["depth"]), "seed": int(z["seed"]), "winners": z["winners"],
            "rng_state": torch.as_tensor(z["rng_state"], dtype=torch.uint8)}
    recorded = {k[4:]: z[k] for k in z.files if k.startswith("out/")}
    losses = {k[5:]: z[k] for k in z.files if k.startswith("loss/")}
    return batch, meta, recorded, losses


# ------------------------------------------------------------------ live PyTorch DataLoader bridge


def _shape_of(v: Any) -> Tuple[int, ...]:
    if hasattr(v, "shape"):
        return tuple(int(d) for d in v.shape)
    return tuple(int(d) for d in np.asarray(v).shape)


def _is_floating(v: Any) -> bool:
    if hasattr(v, "is_floating_point"):
        return bool(v.is_floating_point())
    return bool(np.issubdtype(np.asarray(v).dtype, np.floating))


def _all_finite(v: Any) -> bool:
    if hasattr(v, "isfinite"):
        return bool(v.isfinite().all())
    return bool(np.isfinite(np.asarray(v)).all())


def _to_torch_tree(obj: Any):
    """Recursively convert numpy arrays in a batch dict to torch tensors (zero-copy when possible)."""
    import torch

    if isinstance(obj, Mapping):
        if not any(isinstance(v, (np.ndarray, Mapping)) for v in obj.values()):
            return dict(obj)
        return {k: _to_torch_tree(v) for k, v in obj.items()}
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, np.ndarray):
        return torch.as_tensor(obj)
    return obj


def _slice_tree(obj: Any, idx: int, batch_size: int):
    """Extract example ``idx`` as a leading-dim-1 slice across nested batch dicts."""
    import torch

    if isinstance(obj, Mapping):
        return {k: _slice_tree(v, idx, batch_size) for k, v in obj.items()}
    if torch.is_tensor(obj) and obj.ndim >= 1 and int(obj.shape[0]) == batch_size:
        return obj[idx:idx + 1]
    if isinstance(obj, np.ndarray) and obj.ndim >= 1 and int(obj.shape[0]) == batch_size:
        return obj[idx:idx + 1]
    if isinstance(obj, (list, tuple)) and len(obj) == batch_size:
        return [obj[idx]]
    return obj


def _repeat_tree(obj: Any, k: int):
    """Repeat a leading-dim-1 batch dict ``k`` times along dim 0 for exploration candidates."""
    import torch

    if k == 1:
        return dict(obj) if isinstance(obj, Mapping) else obj
    if isinstance(obj, Mapping):
        return {key: _repeat_tree(val, k) for key, val in obj.items()}
    if torch.is_tensor(obj) and obj.ndim >= 1 and int(obj.shape[0]) == 1:
        return obj.expand(k, *obj.shape[1:])
    if isinstance(obj, np.ndarray) and obj.ndim >= 1 and int(obj.shape[0]) == 1:
        reps = (k,) + (1,) * (obj.ndim - 1)
        return np.tile(obj, reps)
    return obj


def _extract_precomputed_latents(batch: Mapping[str, Any]):
    """Return ``(source_name, tensor)`` if precomputed latents are present, else ``(None, None)``."""
    x1 = batch.get("x_1")
    if isinstance(x1, Mapping) and "local_latents" in x1 and x1["local_latents"] is not None:
        return "x_1['local_latents']", x1["local_latents"]
    for key in ("local_latents", "z_latent"):
        if key in batch and batch[key] is not None:
            return key, batch[key]
    return None, None


def validate_raw_batch(
    batch: Mapping[str, Any],
    *,
    require_ae_inputs: bool = False,
    latent_dim: int = LATENT_PLACEHOLDER,
) -> Tuple[int, int]:
    """Strictly validate a live RFD4 training batch dict. Zero silent zero-fills.

    Returns ``(B, N)`` (batch size, token length). Raises ``KeyError`` with the exact missing key
    and fix, or ``ValueError`` with the exact actual vs expected shape/dtype.
    """
    if not isinstance(batch, Mapping):
        raise TypeError(
            f"RFD4 training batch must be a dict/Mapping of tensors or arrays, got {type(batch).__name__}. "
            f"Ensure your DataLoader collate_fn returns a dict keyed by RFD4 feature names."
        )
    if "padding_mask" not in batch or batch["padding_mask"] is None:
        raise KeyError(
            "Missing required key 'padding_mask' (expected shape [B, N], bool). "
            "Include 'padding_mask' in every batch yielded by your DataLoader."
        )
    pad_shp = _shape_of(batch["padding_mask"])
    if len(pad_shp) != 2 or pad_shp[0] < 1 or pad_shp[1] < 1:
        raise ValueError(
            f"Key 'padding_mask' has shape {pad_shp}, expected 2-D [B, N] with B >= 1 and N >= 1."
        )
    B, N = pad_shp

    for key, tail in REQUIRED_BATCH_KEYS.items():
        if key not in batch or batch[key] is None:
            raise KeyError(
                f"Missing required RFD4 batch key {key!r} (expected shape {(B, N) + tail}). "
                f"Silent zero-fill is disabled; add {key!r} to your dataset/collate_fn."
            )
        got = _shape_of(batch[key])
        want = (B, N) + tail
        if got != want:
            raise ValueError(
                f"RFD4 batch key {key!r} has shape {got}, expected {want} "
                f"(derived from padding_mask shape {(B, N)})."
            )

    # Coordinate source: coords [B, N, 37, 3] (Angstrom), coords_nm [B, N, 37, 3] (nm),
    # or bb_ca / x_1['bb_ca'] [B, N, 3] (nm).
    has_coords = batch.get("coords") is not None
    has_coords_nm = batch.get("coords_nm") is not None
    has_bb_ca = batch.get("bb_ca") is not None
    x1 = batch.get("x_1")
    has_x1_ca = isinstance(x1, Mapping) and x1.get("bb_ca") is not None
    if not (has_coords or has_coords_nm or has_bb_ca or has_x1_ca):
        raise KeyError(
            f"Missing coordinate input: expected one of 'coords' [B, N, 37, 3] (Angstrom), "
            f"'coords_nm' [B, N, 37, 3] (nm), 'bb_ca' [B, N, 3] (nm), or x_1['bb_ca'] [B, N, 3] "
            f"(for B={B}, N={N}). Silent zero-fill is disabled."
        )
    for cname in ("coords", "coords_nm"):
        if batch.get(cname) is not None:
            v = batch[cname]
            got, want = _shape_of(v), (B, N, 37, 3)
            if got != want:
                raise ValueError(f"RFD4 batch key {cname!r} has shape {got}, expected {want}.")
            if not _is_floating(v):
                raise ValueError(f"RFD4 batch key {cname!r} must be floating-point, got {getattr(v, 'dtype', type(v))}.")
            if not _all_finite(v):
                raise ValueError(f"RFD4 batch key {cname!r} contains NaN or Inf.")
    if has_bb_ca:
        v = batch["bb_ca"]
        got, want = _shape_of(v), (B, N, 3)
        if got != want:
            raise ValueError(f"RFD4 batch key 'bb_ca' has shape {got}, expected {want}.")
        if not _is_floating(v) or not _all_finite(v):
            raise ValueError("RFD4 batch key 'bb_ca' must be finite floating-point.")
    if has_x1_ca:
        v = x1["bb_ca"]
        got, want = _shape_of(v), (B, N, 3)
        if got != want:
            raise ValueError(f"RFD4 batch key x_1['bb_ca'] has shape {got}, expected {want}.")
        if not _is_floating(v) or not _all_finite(v):
            raise ValueError("RFD4 batch key x_1['bb_ca'] must be finite floating-point.")

    # Precomputed latents validation if present.
    lat_name, lat_val = _extract_precomputed_latents(batch)
    if lat_val is not None:
        got, want = _shape_of(lat_val), (B, N, int(latent_dim))
        if got != want:
            raise ValueError(
                f"Precomputed latents {lat_name} has shape {got}, expected {want} "
                f"(latent_dim={latent_dim})."
            )
        if not _is_floating(lat_val):
            raise ValueError(f"Precomputed latents {lat_name} must be floating-point.")
        if not _all_finite(lat_val):
            raise ValueError(f"Precomputed latents {lat_name} contains NaN or Inf.")

    # Frozen AE encoder inputs validation when encoding raw structures on-the-fly.
    if require_ae_inputs:
        if not (has_coords or has_coords_nm):
            raise KeyError(
                f"Frozen AE encode() requires atom37 coordinates: missing 'coords_nm' or 'coords' "
                f"(expected shape {(B, N, 37, 3)}, float). Provide atom37 coordinates or precomputed "
                f"'local_latents' [B, N, {latent_dim}]."
            )
        for key, tail in AE_ENCODER_KEYS.items():
            if key not in batch or batch[key] is None:
                raise KeyError(
                    f"Frozen AE encode() requires key {key!r} (expected shape {(B, N) + tail}). "
                    f"Silent zero-fill is disabled; add {key!r} to your batch or pass precomputed 'local_latents'."
                )
            got, want = _shape_of(batch[key]), (B, N) + tail
            if got != want:
                raise ValueError(
                    f"Frozen AE input key {key!r} has shape {got}, expected {want}."
                )

    # Pre-corrupted x_t / t validation if supplied.
    if "x_t" in batch and batch["x_t"] is not None:
        xt = batch["x_t"]
        if not isinstance(xt, Mapping):
            raise ValueError(f"Key 'x_t' must be a dict with 'bb_ca' and 'local_latents', got {type(xt).__name__}.")
        for m, dim in (("bb_ca", 3), ("local_latents", int(latent_dim))):
            if m not in xt or xt[m] is None:
                raise KeyError(f"Pre-corrupted 'x_t' is missing modality {m!r} (expected shape {(B, N, dim)}).")
            got, want = _shape_of(xt[m]), (B, N, dim)
            if got != want:
                raise ValueError(f"x_t[{m!r}] has shape {got}, expected {want}.")
            if not _is_floating(xt[m]) or not _all_finite(xt[m]):
                raise ValueError(f"x_t[{m!r}] must be finite floating-point.")
    if "t" in batch and batch["t"] is not None:
        t_map = batch["t"]
        if not isinstance(t_map, Mapping):
            raise ValueError(f"Key 't' must be a dict with 'bb_ca' and 'local_latents', got {type(t_map).__name__}.")
        for m in ("bb_ca", "local_latents"):
            if m not in t_map or t_map[m] is None:
                raise KeyError(f"Pre-corrupted 't' is missing modality {m!r} (expected shape {(B,)}).")
            got, want = _shape_of(t_map[m]), (B,)
            if got != want:
                raise ValueError(f"t[{m!r}] has shape {got}, expected {want}.")
            if not _is_floating(t_map[m]) or not _all_finite(t_map[m]):
                raise ValueError(f"t[{m!r}] must be finite floating-point.")

    return B, N


def validate_loader_spec(spec: str) -> Tuple[str, str]:
    """Validate a ``module:factory`` CLI spec without importing the module."""
    text = str(spec).strip()
    if ":" not in text:
        raise ValueError(
            f"--data-loader spec must be 'module:factory' (e.g. 'my_pkg.data:make_loader'), got {spec!r}"
        )
    mod_name, attr_name = text.split(":", 1)
    mod_name, attr_name = mod_name.strip(), attr_name.strip()
    if not mod_name or not attr_name:
        raise ValueError(
            f"--data-loader spec must be 'module:factory' with non-empty module and attribute, got {spec!r}"
        )
    return mod_name, attr_name


def load_dataloader_factory(spec: str, **kwargs):
    """Import and invoke a ``module:factory`` spec returning a PyTorch ``DataLoader`` or iterable."""
    mod_name, attr_name = validate_loader_spec(spec)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name, None)
    if obj is None:
        raise AttributeError(f"Module {mod_name!r} has no attribute {attr_name!r} (from --data-loader {spec!r})")
    if callable(obj):
        try:
            dl = obj(**kwargs) if kwargs else obj()
        except TypeError:
            # Zero-arg user factory that ignores optional kwargs.
            dl = obj()
    else:
        dl = obj
    if not isinstance(dl, Iterable):
        raise TypeError(
            f"--data-loader {spec!r} produced {type(dl).__name__}, expected a PyTorch DataLoader or iterable of batch dicts"
        )
    return dl


class FrozenAEEncoder:
    """Lazy, single-load cached wrapper around the frozen RFD4 autoencoder ``encode()``.

    Zero redundant reloads: the AE weights are folded/uploaded once on first use and reused for
    every subsequent batch under ``torch.no_grad()`` (and ``autograd.suspended()`` on TT devices so
    the frozen AE never touches the training tape).

    ``backend``:
      * ``"auto"``: use TT device ``RFD4AutoEncoder`` whenever a TT device or MeshDevice is active,
        otherwise pure-PyTorch ``ae_fold.encode`` on host.
      * ``"device"``: force TT device ``RFD4AutoEncoder(..., parts=("encoder",), fast_encoder=True)``.
      * ``"torch"``: force pure-PyTorch ``ae_fold.fold(..., "encoder")`` + ``ae_fold.encode()``.
    """

    supports_batch: bool = True

    def __init__(
        self,
        state_dict: Optional[Mapping[str, Any]] = None,
        *,
        checkpoint_path: Optional[str | Path] = None,
        backend: str = "auto",
    ):
        backend = str(backend).strip().lower()
        if backend not in ("auto", "device", "torch"):
            raise ValueError(f"FrozenAEEncoder backend must be 'auto', 'device', or 'torch', got {backend!r}")
        if state_dict is None and checkpoint_path is None:
            raise ValueError("FrozenAEEncoder requires state_dict or checkpoint_path")
        self._state_dict = state_dict
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._requested_backend = backend
        self._active_backend: Optional[str] = None
        self._encoder: Any = None
        self._tracer: Any = None
        self._load_count = 0

    @property
    def load_count(self) -> int:
        """How many times the AE weights were loaded/folded (must stay <= 1 across a run)."""
        return self._load_count

    @property
    def active_backend(self) -> Optional[str]:
        return self._active_backend

    @property
    def backend(self) -> str:
        """Active backend once loaded, else resolved/requested backend."""
        return self._active_backend or self._resolve_backend()

    def _resolve_backend(self) -> str:
        backend = self._requested_backend
        if backend != "auto":
            return backend
        try:
            import sys
            if "ttnn" in sys.modules:
                T = sys.modules.get("tt_bio.tenstorrent")
                if T is None:
                    from tt_bio import tenstorrent as T
                dev = getattr(T, "_device", None)
                return "device" if dev is not None else "torch"
        except Exception:
            pass
        return "torch"

    def is_device_backend(self) -> bool:
        return self.backend == "device"

    def attach_tracer(self, tracer) -> None:
        """Wire an ``SPMDMeshTracer`` into the on-device AE encoder for MeshTrace replay."""
        self._tracer = tracer
        if self._encoder is not None and hasattr(self._encoder, "set_tracer"):
            self._encoder.set_tracer(tracer)

    def _extract_ae_sd(self) -> dict:
        if self._state_dict is not None:
            sd = self._state_dict
        else:
            from tt_bio.rfd4 import network as N
            sd, _ = N.load_checkpoint(str(self._checkpoint_path))
        ae_sub = {k[len("autoencoder."):]: v for k, v in sd.items() if k.startswith("autoencoder.")}
        if ae_sub:
            return ae_sub
        ae_short = {k[len("ae."):]: v for k, v in sd.items() if k.startswith("ae.")}
        if ae_short:
            return ae_short
        if any(k.startswith("encoder.") for k in sd):
            return dict(sd)
        raise KeyError(
            "Checkpoint state_dict contains no 'autoencoder.*' or 'encoder.*' keys; "
            "cannot build FrozenAEEncoder. Pass the RFD4 release bundle or AE checkpoint."
        )

    def _ensure_loaded(self) -> None:
        if self._encoder is not None:
            return
        import torch
        ae_sd = self._extract_ae_sd()
        backend = self._resolve_backend()
        if backend == "device":
            import sys
            from tt_bio.rfd4.autoencoder import RFD4AutoEncoder
            if "tt_bio.autograd" in sys.modules:
                from tt_bio import autograd as ag
                with ag.suspended(), torch.no_grad():
                    self._encoder = RFD4AutoEncoder(ae_sd, parts=("encoder",), fast_encoder=True)
            else:
                with torch.no_grad():
                    self._encoder = RFD4AutoEncoder(ae_sd, parts=("encoder",), fast_encoder=True)
            if self._tracer is not None and hasattr(self._encoder, "set_tracer"):
                self._encoder.set_tracer(self._tracer)
        else:
            from tt_bio.rfd4 import ae_fold as AF
            with torch.no_grad():
                self._encoder = AF.fold(ae_sd, "encoder", torch.float32)
        self._active_backend = backend
        self._load_count += 1

    def prepare_encode(self, batch: Mapping[str, Any], *, validate: bool = True):
        """Pure-CPU input validation + AE feature extraction (thread-safe once loaded)."""
        self._ensure_loaded()
        bt = _to_torch_tree(batch)
        if bt.get("coords_nm") is None and bt.get("coords") is not None:
            bt = dict(bt)
            bt["coords_nm"] = bt["coords"].float() / 10.0
        if validate:
            validate_raw_batch(bt, require_ae_inputs=True)
        if self._active_backend == "device" and hasattr(self._encoder, "prepare_encode"):
            return self._encoder.prepare_encode(bt)
        return bt

    def encode_prepared(self, prepared, noise=None) -> dict:
        """Execute a ``prepare_encode`` payload under ``torch.no_grad()``."""
        import sys
        import torch

        self._ensure_loaded()
        with torch.no_grad():
            if self._active_backend == "device":
                if "tt_bio.autograd" in sys.modules:
                    from tt_bio import autograd as ag
                    with ag.suspended():
                        return self._encoder.encode_prepared(prepared, noise=noise)
                return self._encoder.encode_prepared(prepared, noise=noise)
            from tt_bio.rfd4 import ae_fold as AF
            return AF.encode(self._encoder, prepared, noise=noise)

    def encode(self, batch: Mapping[str, Any], noise=None) -> dict:
        """Run the frozen AE encoder under ``torch.no_grad()`` and return ``{z_latent, mean, ...}``."""
        return self.encode_prepared(self.prepare_encode(batch), noise=noise)

    def __call__(self, batch: Mapping[str, Any], noise=None) -> dict:
        return self.encode(batch, noise=noise)


class RFD4BatchBridge:
    """Universal PyTorch ``DataLoader`` / batch iterator bridge for RFD4 flow-matching training.

    Accepts any standard PyTorch ``DataLoader`` (or Python iterable/iterator of batch dicts):
      * Validates every required key and shape strictly (zero silent zero-fills).
      * Supports both raw structure inputs (runs ``ae_encoder`` under ``torch.no_grad()``) and
        precomputed latents (``local_latents`` / ``z_latent`` / ``x_1['local_latents']``).
      * Expands each example to ``exploration_k`` candidates and dynamically samples ``t``,
        ``eps``, stochastic centering offsets, and ``n_recycle`` from a step-indexed seeded
        generator (bit-exact across checkpoint/resume via :meth:`advance_to`).
      * Sets ``strict_feats = True`` on every adapted batch so upstream's feature factory cannot
        silently zero-fill missing conditioning features.
    """

    def __init__(
        self,
        dataloader: Iterable[Mapping[str, Any]],
        *,
        ae_encoder: Optional[Callable] = None,
        exploration_k: int = 4,
        seed: int = 0,
        latent_dim: int = LATENT_PLACEHOLDER,
        sample_ae_noise: bool = False,
        cycle: bool = True,
        depth_override: int = 0,
    ):
        if not isinstance(dataloader, Iterable):
            raise TypeError(
                f"RFD4BatchBridge requires a PyTorch DataLoader or iterable of batch dicts, "
                f"got {type(dataloader).__name__}"
            )
        if int(exploration_k) < 1:
            raise ValueError(f"exploration_k must be >= 1, got {exploration_k}")
        if int(latent_dim) < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        self.dataloader = dataloader
        self.ae_encoder = ae_encoder
        self.exploration_k = int(exploration_k)
        self.seed = int(seed)
        self.latent_dim = int(latent_dim)
        self.sample_ae_noise = bool(sample_ae_noise)
        self.cycle = bool(cycle)
        self.depth_override = int(depth_override)

        self._iter: Optional[Iterator] = None
        self._raw_queue: deque[Tuple[str, dict]] = deque()
        self._consumed_examples = 0
        self._step_counter = 0

    def recycle_depth(self, step: int) -> int:
        """Deterministic per-step recycle depth (reproducible across resume and ranks)."""
        if self.depth_override > 0:
            return self.depth_override
        from .rfd4_objective import RECYCLE, recycle_depth as _upstream_depth
        if self.seed == 0:
            return _upstream_depth(int(step))
        rng = np.random.default_rng(RECYCLE["seed_base"] + self.seed * 1_000_003 + int(step))
        return int(np.clip(rng.poisson(RECYCLE["lam"]), 1, RECYCLE["max"]))

    def _refill_queue(self) -> None:
        if self._iter is None:
            self._iter = iter(self.dataloader)
        try:
            raw = next(self._iter)
        except StopIteration:
            if not self.cycle:
                raise
            # Re-iterate DataLoader / iterable for the next epoch.
            new_iter = iter(self.dataloader)
            if new_iter is self._iter:
                raise StopIteration(
                    "RFD4BatchBridge exhausted a single-pass iterator; pass a re-iterable "
                    "PyTorch DataLoader/Iterable or set steps <= dataset length."
                ) from None
            self._iter = new_iter
            try:
                raw = next(self._iter)
            except StopIteration as exc:
                raise ValueError("DataLoader yielded zero batches.") from exc

        bt = _to_torch_tree(raw)
        B, _N = validate_raw_batch(bt, require_ae_inputs=False, latent_dim=self.latent_dim)
        # If the batch is already pre-corrupted with K candidates for a single example, keep whole.
        is_precorrupted = (
            isinstance(bt.get("x_1"), Mapping)
            and isinstance(bt.get("x_t"), Mapping)
            and isinstance(bt.get("t"), Mapping)
        )
        if is_precorrupted or B == 1:
            ex_id = self._name_for(bt, 0)
            self._raw_queue.append((ex_id, bt))
        else:
            for i in range(B):
                ex_id = self._name_for(bt, i)
                self._raw_queue.append((ex_id, _slice_tree(bt, i, B)))

    def _name_for(self, bt: Mapping[str, Any], idx: int) -> str:
        for key in ("example_id", "example_ids", "name", "id"):
            val = bt.get(key)
            if val is None:
                continue
            if isinstance(val, (list, tuple)) and idx < len(val):
                return str(val[idx])
            if isinstance(val, np.ndarray) and val.ndim >= 1 and idx < len(val):
                return str(val[idx])
            if isinstance(val, str):
                return val
        return f"live_{self._consumed_examples + len(self._raw_queue):06d}"

    def peek_first(self) -> dict:
        """Peek the first raw example without consuming it (used to infer token length ``n``)."""
        if not self._raw_queue:
            self._refill_queue()
        return self._raw_queue[0][1]

    def advance_to(self, step: int, world: int = 1) -> None:
        """Skip the first ``step * world`` raw examples without running AE encode (for resume)."""
        target = int(step) * int(world)
        while self._consumed_examples < target:
            if not self._raw_queue:
                self._refill_queue()
            self._raw_queue.popleft()
            self._consumed_examples += 1
        self._step_counter = int(step)

    def adapt_batch(
        self,
        raw_batch: Mapping[str, Any],
        *,
        step: int = 0,
        example_idx: int = 0,
        name: Optional[str] = None,
    ) -> Tuple[str, dict, dict, dict, dict]:
        """Validate, encode (if needed), and dynamically corrupt one example into ``rfd4_run`` format.

        Returns ``(name, batch_dict, meta, recorded, ref_losses)`` matching :func:`load_batch`.
        """
        import torch
        from . import rfd4_objective as RO

        bt = dict(_to_torch_tree(raw_batch))
        ex_name = name or self._name_for(bt, 0)
        depth = self.recycle_depth(step)
        meta = {
            "depth": int(depth),
            "seed": self.seed,
            "winners": np.array([-1], dtype=np.int64),
        }

        # Normalize coords / coords_nm so downstream glue & AE see both consistently.
        if bt.get("coords_nm") is None and bt.get("coords") is not None:
            bt["coords_nm"] = bt["coords"].float() / 10.0
        elif bt.get("coords") is None and bt.get("coords_nm") is not None:
            bt["coords"] = bt["coords_nm"].float() * 10.0

        # Ensure padding_mask and boolean masks are bool tensors.
        for bkey in ("padding_mask", "is_in_context_conditioning", "supports_local_latent", "is_resolved_mask"):
            if bkey in bt and torch.is_tensor(bt[bkey]) and bt[bkey].dtype != torch.bool:
                bt[bkey] = bt[bkey].bool()

        # Pre-corrupted passthrough (after strict validation).
        if (
            isinstance(bt.get("x_1"), Mapping)
            and isinstance(bt.get("x_t"), Mapping)
            and isinstance(bt.get("t"), Mapping)
        ):
            validate_raw_batch(bt, require_ae_inputs=False, latent_dim=self.latent_dim)
            bt["strict_feats"] = True
            return ex_name, bt, meta, {}, {}

        # Check whether latents are precomputed or must be encoded by the frozen AE.
        _lat_name, pre_lat = _extract_precomputed_latents(bt)
        need_ae = pre_lat is None
        B, N = validate_raw_batch(bt, require_ae_inputs=need_ae, latent_dim=self.latent_dim)
        if B != 1:
            raise ValueError(
                f"adapt_batch() expects a single-example batch (B=1) to expand to exploration_k={self.exploration_k}, "
                f"got B={B}. Use next_example() to automatically split multi-example DataLoader batches."
            )

        # Deterministic step-indexed RNG (bit-exact across checkpoint/resume).
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(step), int(example_idx)]))

        # 1) Clean bb_ca in nm: [1, N, 3]
        x1_in = bt.get("x_1") if isinstance(bt.get("x_1"), Mapping) else {}
        if "bb_ca" in x1_in and x1_in["bb_ca"] is not None:
            ca_t = x1_in["bb_ca"].float()
        elif bt.get("bb_ca") is not None:
            ca_t = bt["bb_ca"].float()
        else:
            ca_t = bt["coords_nm"][:, :, 1, :].float()

        # 2) Clean local_latents: [1, N, latent_dim]
        if pre_lat is not None:
            lat_t = pre_lat.float()
        else:
            if self.ae_encoder is None:
                raise KeyError(
                    f"Batch {ex_name!r} has no precomputed latents ('local_latents' / 'z_latent' / "
                    f"x_1['local_latents']) and no frozen AE encoder was provided. Pass ae_encoder=... "
                    f"(or --ae-backend device|torch) or include precomputed 'local_latents' [B, N, {self.latent_dim}]."
                )
            ae_noise = (
                torch.from_numpy(rng.standard_normal((1, N, self.latent_dim)).astype(np.float32))
                if self.sample_ae_noise else None
            )
            with torch.no_grad():
                enc_out = self.ae_encoder(bt, noise=ae_noise) if ae_noise is not None else self.ae_encoder(bt)
            raw_z = enc_out["z_latent"] if isinstance(enc_out, Mapping) else enc_out
            lat_t = torch.as_tensor(raw_z, dtype=torch.float32)
            want_lat = (1, N, self.latent_dim)
            if tuple(int(d) for d in lat_t.shape) != want_lat:
                raise ValueError(
                    f"Frozen AE encoder returned z_latent with shape {tuple(lat_t.shape)}, expected {want_lat}."
                )
            if not bool(lat_t.isfinite().all()):
                raise ValueError(f"Frozen AE encoder returned non-finite z_latent on example {ex_name!r}.")

        # 3) Expand example to K exploration candidates along dim 0 & run flow-matching corruption.
        return self._corrupt_one(ex_name, bt, meta, rng, ca_t, lat_t)

    def _corrupt_one(
        self,
        ex_name: str,
        bt: dict,
        meta: dict,
        rng: np.random.Generator,
        ca_t,
        lat_t,
    ) -> Tuple[str, dict, dict, dict, dict]:
        import torch
        from . import rfd4_objective as RO

        N = int(bt["padding_mask"].shape[1])
        K = self.exploration_k
        expanded = _repeat_tree(bt, K)
        ca_k = ca_t.expand(K, -1, -1).contiguous().double().numpy()
        lat_k = lat_t.expand(K, -1, -1).contiguous().double().numpy()

        # 4) Sample t (shared across the K candidates of this example), eps, and molecule offsets.
        t_bb = np.repeat(RO.sample_t(rng, (1,), "bb_ca"), K)
        t_ll = np.repeat(RO.sample_t(rng, (1,), "local_latents"), K)
        t_dict = {"bb_ca": t_bb, "local_latents": t_ll}
        eps = {
            "bb_ca": rng.standard_normal((K, N, 3)),
            "local_latents": rng.standard_normal((K, N, self.latent_dim)),
        }
        gid_np = np.asarray(expanded["molecule_iid"].cpu().numpy(), np.int64)
        offsets = {int(g): rng.standard_normal((K, 3)) for g in np.unique(gid_np)}

        # 5) Run upstream's exact flow-matching corruption.
        corrupt_in = {
            "padding_mask": expanded["padding_mask"].cpu().numpy(),
            "is_in_context_conditioning": expanded["is_in_context_conditioning"].cpu().numpy(),
            "supports_local_latent": expanded["supports_local_latent"].cpu().numpy(),
            "is_resolved_mask": expanded["is_resolved_mask"].cpu().numpy(),
            "molecule_iid": gid_np,
        }
        if expanded.get("coord_cond_mask") is not None:
            corrupt_in["coord_cond_mask"] = expanded["coord_cond_mask"].cpu().numpy()

        corr = RO.corrupt(corrupt_in, {"bb_ca": ca_k, "local_latents": lat_k}, t_dict, eps, offsets)
        expanded["x_0"] = {m: torch.from_numpy(corr["x_0"][m].astype(np.float32)) for m in RO.MODES}
        expanded["x_1"] = {m: torch.from_numpy(corr["x_1"][m].astype(np.float32)) for m in RO.MODES}
        expanded["x_t"] = {m: torch.from_numpy(corr["x_t"][m].astype(np.float32)) for m in RO.MODES}
        expanded["t"] = {m: torch.from_numpy(t_dict[m].astype(np.float32)) for m in RO.MODES}
        expanded["strict_feats"] = True

        return ex_name, expanded, meta, {}, {}

    def _partial_corrupt_one(
        self,
        ex_name: str,
        bt: dict,
        meta: dict,
        rng: np.random.Generator,
        ca_t,
    ) -> Tuple[Tuple[str, dict, dict, dict, dict], dict]:
        """Run exact flow-matching corruption for ``bb_ca`` + ``t`` + ``x_0`` before AE encoding.

        Consumes the exact same ``rng`` draws in the exact same order as :meth:`_corrupt_one`,
        producing a complete ``expanded`` dict with zero placeholders for ``x_1['local_latents']``
        and ``x_t['local_latents']``, plus float64 metadata (``emit_ll``, ``t_ll``, ``x0_ll``)
        so :meth:`finish_many_inplace` can fill ``local_latents`` bit-identically in one
        vectorized op after on-device AE returns ``z_latent``.
        """
        import torch
        from . import rfd4_objective as RO

        N = int(bt["padding_mask"].shape[1])
        K = self.exploration_k
        expanded = _repeat_tree(bt, K)
        ca_k = ca_t.expand(K, -1, -1).contiguous().double().numpy()
        zero_lat_k = np.zeros((K, N, self.latent_dim), dtype=np.float64)

        t_bb = np.repeat(RO.sample_t(rng, (1,), "bb_ca"), K)
        t_ll = np.repeat(RO.sample_t(rng, (1,), "local_latents"), K)
        t_dict = {"bb_ca": t_bb, "local_latents": t_ll}
        eps = {
            "bb_ca": rng.standard_normal((K, N, 3)),
            "local_latents": rng.standard_normal((K, N, self.latent_dim)),
        }
        gid_np = np.asarray(expanded["molecule_iid"].cpu().numpy(), np.int64)
        offsets = {int(g): rng.standard_normal((K, 3)) for g in np.unique(gid_np)}

        corrupt_in = {
            "padding_mask": expanded["padding_mask"].cpu().numpy(),
            "is_in_context_conditioning": expanded["is_in_context_conditioning"].cpu().numpy(),
            "supports_local_latent": expanded["supports_local_latent"].cpu().numpy(),
            "is_resolved_mask": expanded["is_resolved_mask"].cpu().numpy(),
            "molecule_iid": gid_np,
        }
        if expanded.get("coord_cond_mask") is not None:
            corrupt_in["coord_cond_mask"] = expanded["coord_cond_mask"].cpu().numpy()

        corr = RO.corrupt(corrupt_in, {"bb_ca": ca_k, "local_latents": zero_lat_k}, t_dict, eps, offsets)
        emit_ll = RO.masks(corrupt_in)["emit"]["local_latents"].astype(np.float64)
        expanded["x_0"] = {m: torch.from_numpy(corr["x_0"][m].astype(np.float32)) for m in RO.MODES}
        expanded["x_1"] = {m: torch.from_numpy(corr["x_1"][m].astype(np.float32)) for m in RO.MODES}
        expanded["x_t"] = {m: torch.from_numpy(corr["x_t"][m].astype(np.float32)) for m in RO.MODES}
        expanded["t"] = {m: torch.from_numpy(t_dict[m].astype(np.float32)) for m in RO.MODES}
        expanded["strict_feats"] = True

        ll_meta = {
            "emit_ll": emit_ll,                    # [K, N] float64
            "t_ll": t_ll.astype(np.float64),       # [K] float64
            "x0_ll": corr["x_0"]["local_latents"], # [K, N, D] float64
        }
        return (ex_name, expanded, meta, {}, {}), ll_meta

    def _try_prepare_many_batched_partial(
        self,
        raw_items: list[Tuple[str, Mapping[str, Any], int, int]],
    ) -> Optional[dict]:
        """Vectorized fast-path for ``prepare_many(..., partial_corrupt=True)``.

        Validates and corrupts all ``M`` single-example (B=1), uniform-N, raw (unencoded) items
        in one batched pass instead of ``M`` per-example Python loops, eliminating ~150x Python
        GIL/torch-dispatch overhead when running in a background prefetch thread alongside device
        execution. Bit-identical to the per-example path. Returns ``None`` to fall back on any
        heterogeneous, pre-corrupted, or pre-encoded batch.
        """
        import torch
        from . import rfd4_objective as RO

        M = len(raw_items)
        if M == 0:
            return None

        _tpm0 = time.perf_counter()
        bts: list[dict] = []
        names: list[str] = []
        steps: list[int] = []
        ex_idxs: list[int] = []
        N_common: Optional[int] = None
        has_coords_nm_all = True
        has_coords_all = True
        has_bb_ca_any = False
        has_ccm_all = True
        has_ccm_any = False

        for ex_name, raw_batch, step, example_idx in raw_items:
            if not isinstance(raw_batch, Mapping):
                return None
            # Fall back for pre-corrupted or pre-encoded items.
            if (
                isinstance(raw_batch.get("x_1"), Mapping)
                or raw_batch.get("x_t") is not None
                or raw_batch.get("t") is not None
                or raw_batch.get("local_latents") is not None
                or raw_batch.get("z_latent") is not None
            ):
                return None
            pm = raw_batch.get("padding_mask")
            if pm is None or not torch.is_tensor(pm) or pm.ndim != 2 or int(pm.shape[0]) != 1:
                return None
            n_i = int(pm.shape[1])
            if n_i < 1:
                return None
            if N_common is None:
                N_common = n_i
            elif n_i != N_common:
                return None
            bt = dict(_to_torch_tree(raw_batch))
            if bt.get("bb_ca") is not None:
                has_bb_ca_any = True
            if bt.get("coords_nm") is None:
                has_coords_nm_all = False
            if bt.get("coords") is None:
                has_coords_all = False
            if bt.get("coord_cond_mask") is not None:
                has_ccm_any = True
            else:
                has_ccm_all = False
            bts.append(bt)
            names.append(ex_name or self._name_for(bt, 0))
            steps.append(int(step))
            ex_idxs.append(int(example_idx))

        if (not has_coords_nm_all and not has_coords_all) or (has_ccm_any and not has_ccm_all) or has_bb_ca_any:
            return None
        assert N_common is not None
        N = N_common

        # Pure-Python shape validation across all M examples (0 torch ops / 0 GIL drops).
        for bt in bts:
            for key, tail in REQUIRED_BATCH_KEYS.items():
                v = bt.get(key)
                if v is None:
                    return None
                if not torch.is_tensor(v) or tuple(int(d) for d in v.shape) != (1, N) + tail:
                    return None
            for key, tail in AE_ENCODER_KEYS.items():
                v = bt.get(key)
                if v is None:
                    return None
                if not torch.is_tensor(v) or tuple(int(d) for d in v.shape) != (1, N) + tail:
                    return None

        # Stack only the keys needed for AE encoding + flow-matching corruption (~12 ops total).
        _BATCH_KEYS = (
            "atom37_mask",
            "chain_iid",
            "incident_bond_type_counts",
            "ground_truth_element",
            "charge",
            "token_type",
            "padding_mask",
            "is_in_context_conditioning",
            "supports_local_latent",
            "is_resolved_mask",
            "molecule_iid",
        )
        stacked_all: dict[str, Any] = {}
        for k in _BATCH_KEYS:
            stacked_all[k] = torch.cat([d[k] for d in bts], dim=0)
        for bkey in ("padding_mask", "is_in_context_conditioning", "supports_local_latent", "is_resolved_mask"):
            if stacked_all[bkey].dtype != torch.bool:
                stacked_all[bkey] = stacked_all[bkey].bool()
                for i, bt in enumerate(bts):
                    bt[bkey] = stacked_all[bkey][i:i + 1]
        if has_ccm_all:
            stacked_all["coord_cond_mask"] = torch.cat([d["coord_cond_mask"] for d in bts], dim=0)
        if has_coords_nm_all:
            stacked_all["coords_nm"] = torch.cat([d["coords_nm"] for d in bts], dim=0)
            if not stacked_all["coords_nm"].is_floating_point() or not bool(stacked_all["coords_nm"].isfinite().all()):
                return None
            if has_coords_all:
                stacked_all["coords"] = torch.cat([d["coords"] for d in bts], dim=0)
            else:
                c_ang = stacked_all["coords_nm"].float() * 10.0
                stacked_all["coords"] = c_ang
                for i, bt in enumerate(bts):
                    if bt.get("coords") is None:
                        bt["coords"] = c_ang[i:i + 1]
        else:
            c_ang = torch.cat([d["coords"] for d in bts], dim=0)
            if not c_ang.is_floating_point() or not bool(c_ang.isfinite().all()):
                return None
            stacked_all["coords"] = c_ang
            stacked_all["coords_nm"] = c_ang.float() / 10.0
            for i, bt in enumerate(bts):
                if bt.get("coords_nm") is None:
                    bt["coords_nm"] = stacked_all["coords_nm"][i:i + 1]

        # Draw per-example RNG in the exact same order as the per-example path (bit-identical).
        K = self.exploration_k
        D = self.latent_dim
        ae_noise_arr = np.empty((M, N, D), dtype=np.float32) if self.sample_ae_noise else None
        t_bb_all = np.empty((M, K), dtype=np.float64)
        t_ll_all = np.empty((M, K), dtype=np.float64)
        eps_bb_all = np.empty((M, K, N, 3), dtype=np.float64)
        eps_ll_all = np.empty((M, K, N, D), dtype=np.float64)

        pad_np = stacked_all["padding_mask"].cpu().numpy()
        icc_np = stacked_all["is_in_context_conditioning"].cpu().numpy()
        sll_np = stacked_all["supports_local_latent"].cpu().numpy()
        gid_np = stacked_all["molecule_iid"].cpu().numpy().astype(np.int64, copy=False)  # [M, N]

        emit_bb = pad_np & ~icc_np              # [M, N] bool
        emit_ll = emit_bb & sll_np              # [M, N] bool
        if has_ccm_all:
            ccm_np = stacked_all["coord_cond_mask"].cpu().numpy().astype(bool, copy=False)
            off_bb = emit_bb & ~ccm_np
        else:
            off_bb = emit_bb

        off_shift = np.zeros((M, K, N, 3), dtype=np.float64)
        for i in range(M):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, steps[i], ex_idxs[i]]))
            if ae_noise_arr is not None:
                ae_noise_arr[i] = rng.standard_normal((N, D)).astype(np.float32)
            t_bb_all[i] = RO.sample_t(rng, (1,), "bb_ca")[0]
            t_ll_all[i] = RO.sample_t(rng, (1,), "local_latents")[0]
            eps_bb_all[i] = rng.standard_normal((K, N, 3))
            eps_ll_all[i] = rng.standard_normal((K, N, D))
            gid_i = gid_np[i]
            off_i = off_bb[i]
            uniq_all = np.unique(gid_i)
            offsets_i = {int(g): rng.standard_normal((K, 3)) for g in uniq_all}
            for g in np.unique(gid_i[off_i]):
                gm = off_i & (gid_i == g)
                off_shift[i, :, gm, :] += (RO.STOCHASTIC_CENTERING_SCALE * offsets_i[int(g)])[:, None, :]

        # Vectorized float64 corruption over all [M, K, N, ...] (bit-identical to RO.corrupt).
        e_bb = emit_bb[:, None, :, None].astype(np.float64)
        x0_bb = eps_bb_all * e_bb
        cnt_bb = np.maximum(e_bb.sum(-2, keepdims=True), 1e-12)
        x0_bb = (x0_bb - (x0_bb * e_bb).sum(-2, keepdims=True) / cnt_bb) * e_bb
        ca_all = stacked_all["coords_nm"][:, :, 1, :].float().cpu().numpy().astype(np.float64)  # [M, N, 3]
        x1_bb = np.broadcast_to(ca_all[:, None, :, :], (M, K, N, 3)) * e_bb
        x0_bb_off = (x0_bb + off_shift) * e_bb
        t_bb_e = t_bb_all[:, :, None, None]
        xt_bb = ((1.0 - t_bb_e) * x0_bb_off + t_bb_e * x1_bb) * e_bb

        e_ll = emit_ll[:, None, :, None].astype(np.float64)
        x0_ll = eps_ll_all * e_ll
        x1_ll_zero = np.zeros((M, K, N, D), dtype=np.float32)
        xt_ll_zero = np.zeros((M, K, N, D), dtype=np.float32)

        x0_bb_t = torch.from_numpy(x0_bb.astype(np.float32))
        x1_bb_t = torch.from_numpy(x1_bb.astype(np.float32))
        xt_bb_t = torch.from_numpy(xt_bb.astype(np.float32))
        x0_ll_t = torch.from_numpy(x0_ll.astype(np.float32))
        x1_ll_t = torch.from_numpy(x1_ll_zero)
        xt_ll_t = torch.from_numpy(xt_ll_zero)
        t_bb_t = torch.from_numpy(t_bb_all.astype(np.float32))
        t_ll_t = torch.from_numpy(t_ll_all.astype(np.float32))

        entries: list[dict] = []
        depth_cache: dict[int, int] = {}
        for i in range(M):
            st = steps[i]
            d = depth_cache.get(st)
            if d is None:
                d = int(self.recycle_depth(st))
                depth_cache[st] = d
            meta = {"depth": d, "seed": self.seed, "winners": np.array([-1], dtype=np.int64)}
            expanded = _repeat_tree(bts[i], K)
            expanded["x_0"] = {"bb_ca": x0_bb_t[i], "local_latents": x0_ll_t[i]}
            expanded["x_1"] = {"bb_ca": x1_bb_t[i], "local_latents": x1_ll_t[i]}
            expanded["x_t"] = {"bb_ca": xt_bb_t[i], "local_latents": xt_ll_t[i]}
            expanded["t"] = {"bb_ca": t_bb_t[i], "local_latents": t_ll_t[i]}
            expanded["strict_feats"] = True
            entries.append({
                "kind": "need_ae_partial",
                "ex_name": names[i],
                "bt": bts[i],
                "ae_noise": None,
                "N": N,
                "result": (names[i], expanded, meta, {}, {}),
                "ll_meta": None,
            })

        _tpm1 = time.perf_counter()
        _AE_KEYS = (
            "atom37_mask",
            "coords_nm",
            "coords",
            "chain_iid",
            "incident_bond_type_counts",
            "ground_truth_element",
            "charge",
            "token_type",
            "padding_mask",
            "is_in_context_conditioning",
            "supports_local_latent",
        )
        ae_stacked = {k: stacked_all[k] for k in _AE_KEYS if k in stacked_all}
        stacked_noise = torch.from_numpy(ae_noise_arr) if ae_noise_arr is not None else None
        _tpm2 = time.perf_counter()
        if isinstance(self.ae_encoder, FrozenAEEncoder) and getattr(self.ae_encoder, "_encoder", None) is not None:
            ae_prepped = self.ae_encoder.prepare_encode(ae_stacked, validate=False)
        elif hasattr(self.ae_encoder, "prepare_encode") and getattr(self.ae_encoder, "_encoder", None) is not None:
            ae_prepped = self.ae_encoder.prepare_encode(ae_stacked)
        else:
            ae_prepped = None
        _tpm3 = time.perf_counter()

        emit_ll_k = np.broadcast_to(emit_ll[:, None, :].astype(np.float64), (M, K, N))
        batched_ae = {
            "indices": list(range(M)),
            "N": N,
            "stacked": None if ae_prepped is not None else ae_stacked,
            "noise": stacked_noise,
            "prepped": ae_prepped,
            "ll_stacked": {
                "emit_ll": emit_ll_k,
                "t_ll": t_ll_all,
                "x0_ll": x0_ll,
            },
        }
        return {
            "entries": entries,
            "batched_ae": batched_ae,
            "partial_corrupt": True,
            "_pm_sub": (_tpm1 - _tpm0, _tpm2 - _tpm1, _tpm3 - _tpm2),
        }

    def prepare_many(
        self,
        raw_items: list[Tuple[str, Mapping[str, Any], int, int]],
        *,
        partial_corrupt: bool = False,
    ) -> dict:
        """Pure-CPU batch prep for ``finish_many`` (safe in background prefetch thread once AE is loaded).

        Normalizes ``M`` raw examples, draws per-example RNG state bit-identical to :meth:`adapt_batch`,
        stacks all examples needing AE encoding into one ``[M_ae, N, ...]`` batch, and precomputes CPU
        AE features when using the on-device AE backend. When ``partial_corrupt=True``, also performs
        all non-latent corruption in the background so ``SPMDPrefetcher._compute`` can run in the
        background before device AE encoding.
        """
        import torch

        can_batch_ae = bool(
            self.ae_encoder is not None
            and (isinstance(self.ae_encoder, FrozenAEEncoder) or getattr(self.ae_encoder, "supports_batch", False))
        )
        if partial_corrupt and can_batch_ae:
            fast = self._try_prepare_many_batched_partial(raw_items)
            if fast is not None:
                return fast

        _tpm0 = time.perf_counter()
        entries: list[dict] = []
        ae_indices: list[int] = []
        ae_ns: set[int] = set()

        for ex_name, raw_batch, step, example_idx in raw_items:
            bt = dict(_to_torch_tree(raw_batch))
            ex_name = ex_name or self._name_for(bt, 0)
            depth = self.recycle_depth(step)
            meta = {"depth": int(depth), "seed": self.seed, "winners": np.array([-1], dtype=np.int64)}

            if bt.get("coords_nm") is None and bt.get("coords") is not None:
                bt["coords_nm"] = bt["coords"].float() / 10.0
            elif bt.get("coords") is None and bt.get("coords_nm") is not None:
                bt["coords"] = bt["coords_nm"].float() * 10.0

            for bkey in ("padding_mask", "is_in_context_conditioning", "supports_local_latent", "is_resolved_mask"):
                if bkey in bt and torch.is_tensor(bt[bkey]) and bt[bkey].dtype != torch.bool:
                    bt[bkey] = bt[bkey].bool()

            if (
                isinstance(bt.get("x_1"), Mapping)
                and isinstance(bt.get("x_t"), Mapping)
                and isinstance(bt.get("t"), Mapping)
            ):
                validate_raw_batch(bt, require_ae_inputs=False, latent_dim=self.latent_dim)
                bt["strict_feats"] = True
                entries.append({"kind": "precorrupted", "result": (ex_name, bt, meta, {}, {})})
                continue

            _lat_name, pre_lat = _extract_precomputed_latents(bt)
            need_ae = pre_lat is None
            B, N = validate_raw_batch(bt, require_ae_inputs=need_ae, latent_dim=self.latent_dim)
            if B != 1:
                raise ValueError(
                    f"adapt_batch_many() expects single-example items (B=1), got B={B} for {ex_name!r}."
                )
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(step), int(example_idx)]))
            x1_in = bt.get("x_1") if isinstance(bt.get("x_1"), Mapping) else {}
            if "bb_ca" in x1_in and x1_in["bb_ca"] is not None:
                ca_t = x1_in["bb_ca"].float()
            elif bt.get("bb_ca") is not None:
                ca_t = bt["bb_ca"].float()
            else:
                ca_t = bt["coords_nm"][:, :, 1, :].float()

            if pre_lat is not None:
                if partial_corrupt:
                    res = self._corrupt_one(ex_name, bt, meta, rng, ca_t, pre_lat.float())
                    entries.append({"kind": "precorrupted", "result": res})
                else:
                    entries.append({
                        "kind": "ready", "ex_name": ex_name, "bt": bt, "meta": meta,
                        "rng": rng, "ca_t": ca_t, "lat_t": pre_lat.float(), "N": N,
                    })
                continue

            if self.ae_encoder is None:
                raise KeyError(
                    f"Batch {ex_name!r} has no precomputed latents ('local_latents' / 'z_latent' / "
                    f"x_1['local_latents']) and no frozen AE encoder was provided. Pass ae_encoder=... "
                    f"(or --ae-backend device|torch) or include precomputed 'local_latents' [B, N, {self.latent_dim}]."
                )
            ae_noise = (
                torch.from_numpy(rng.standard_normal((1, N, self.latent_dim)).astype(np.float32))
                if self.sample_ae_noise else None
            )
            idx = len(entries)
            if partial_corrupt:
                partial_res, ll_meta = self._partial_corrupt_one(ex_name, bt, meta, rng, ca_t)
                entries.append({
                    "kind": "need_ae_partial", "ex_name": ex_name, "bt": bt,
                    "ae_noise": ae_noise, "N": N,
                    "result": partial_res, "ll_meta": ll_meta,
                })
            else:
                entries.append({
                    "kind": "need_ae", "ex_name": ex_name, "bt": bt, "meta": meta,
                    "rng": rng, "ca_t": ca_t, "ae_noise": ae_noise, "N": N,
                })
            ae_indices.append(idx)
            ae_ns.add(N)

        _tpm1 = time.perf_counter()
        _tpm2 = _tpm1
        _tpm3 = _tpm1
        batched_ae = None
        if ae_indices and can_batch_ae and len(ae_ns) == 1:
            ae_bts = [entries[i]["bt"] for i in ae_indices]
            common_keys = set(ae_bts[0].keys())
            for d in ae_bts[1:]:
                common_keys &= set(d.keys())
            if getattr(self.ae_encoder, "backend", None) == "device":
                # Device AE encoder_features only reads these 10 keys; avoid cat'ing huge
                # unused [1, N, N, C] pair/RLT tensors (saves GBs of transient RAM & page faults).
                _AE_DEVICE_KEYS = frozenset({
                    "atom37_mask",
                    "coords_nm",
                    "coords",
                    "chain_iid",
                    "incident_bond_type_counts",
                    "ground_truth_element",
                    "charge",
                    "token_type",
                    "padding_mask",
                    "is_in_context_conditioning",
                    "supports_local_latent",
                })
                common_keys &= _AE_DEVICE_KEYS
            stacked: dict[str, Any] = {}
            for k in common_keys:
                v0 = ae_bts[0][k]
                if not (torch.is_tensor(v0) and v0.ndim >= 1 and int(v0.shape[0]) == 1):
                    continue
                tail = tuple(int(x) for x in v0.shape[1:])
                if all(
                    torch.is_tensor(d[k])
                    and tuple(int(x) for x in d[k].shape[1:]) == tail
                    and d[k].dtype == v0.dtype
                    for d in ae_bts[1:]
                ):
                    stacked[k] = torch.cat([d[k] for d in ae_bts], dim=0)
            stacked_noise = (
                torch.cat([entries[i]["ae_noise"] for i in ae_indices], dim=0)
                if self.sample_ae_noise else None
            )
            _tpm2 = time.perf_counter()
            if isinstance(self.ae_encoder, FrozenAEEncoder) and getattr(self.ae_encoder, "_encoder", None) is not None:
                ae_prepped = self.ae_encoder.prepare_encode(stacked, validate=False)
            elif hasattr(self.ae_encoder, "prepare_encode") and getattr(self.ae_encoder, "_encoder", None) is not None:
                ae_prepped = self.ae_encoder.prepare_encode(stacked)
            else:
                ae_prepped = None
            _tpm3 = time.perf_counter()
            ll_stacked = None
            if partial_corrupt:
                ll_stacked = {
                    "emit_ll": np.stack([entries[i]["ll_meta"]["emit_ll"] for i in ae_indices], axis=0),
                    "t_ll": np.stack([entries[i]["ll_meta"]["t_ll"] for i in ae_indices], axis=0),
                    "x0_ll": np.stack([entries[i]["ll_meta"]["x0_ll"] for i in ae_indices], axis=0),
                }
            batched_ae = {
                "indices": ae_indices,
                "N": next(iter(ae_ns)),
                "stacked": None if ae_prepped is not None else stacked,
                "noise": stacked_noise,
                "prepped": ae_prepped,
                "ll_stacked": ll_stacked,
            }
        return {
            "entries": entries,
            "batched_ae": batched_ae,
            "partial_corrupt": partial_corrupt,
            "_pm_sub": (_tpm1 - _tpm0, _tpm2 - _tpm1, _tpm3 - _tpm2),
        }

    def encode_device_ae_only(
        self,
        prepped_step: dict,
    ) -> Tuple[Optional[Any], float]:
        """Run ONLY the batched frozen DeviceAE forward pass (no CPU f64 corruption or patching).

        Used by the ``xhost`` idle-device overlap callback so the 32 BH chips run frozen
        DeviceAE during 100GbE TCP reduction while the ~6-8 ms CPU float64 corruption +
        ``patch_local_latents_into`` runs at the start of step ``t+1`` overlapped with
        non-blocking ``run_refold`` (~22 ms) for zero wall-clock cost.
        """
        import torch

        batched_ae = prepped_step.get("batched_ae")
        if batched_ae is None or batched_ae.get("ll_stacked") is None:
            return None, 0.0
        t_ae0 = time.perf_counter()
        ae_indices = batched_ae["indices"]
        N = batched_ae["N"]
        noise = batched_ae["noise"]
        with torch.no_grad():
            if batched_ae["prepped"] is not None:
                enc_out = self.ae_encoder.encode_prepared(batched_ae["prepped"], noise=noise)
            elif noise is not None:
                enc_out = self.ae_encoder(batched_ae["stacked"], noise=noise)
            else:
                enc_out = self.ae_encoder(batched_ae["stacked"])
        raw_z = enc_out["z_latent"] if isinstance(enc_out, Mapping) else enc_out
        z_all = torch.as_tensor(raw_z, dtype=torch.float32)
        want_all = (len(ae_indices), N, self.latent_dim)
        if tuple(int(d) for d in z_all.shape) != want_all:
            raise ValueError(
                f"Frozen AE encoder returned z_latent with shape {tuple(z_all.shape)}, expected {want_all}."
            )
        if not bool(z_all.isfinite().all()):
            raise ValueError("Frozen AE encoder returned non-finite z_latent in batched encode.")
        return z_all, time.perf_counter() - t_ae0

    def finish_many_inplace(
        self,
        prepped_step: dict,
        rank_bts: Sequence[Mapping[str, Any]],
        *,
        world: int,
        mbs: int,
        pre_z_all: Optional[Any] = None,
        pre_ae_encode_s: float = 0.0,
    ) -> Tuple[Optional[Any], float]:
        """Run device AE on a ``partial_corrupt=True`` step and patch ``local_latents`` in-place.

        Bit-identical to :meth:`finish_many` + ``stack_batches``, but executes only the batched
        AE encode + one vectorized float64 corruption op on the main thread (< 1 ms host time).
        Returns ``(xt_ll_all_f32, ae_encode_s)`` where ``xt_ll_all_f32`` has shape
        ``[world * mbs * K, N, latent_dim]`` float32.
        """
        import torch

        entries = prepped_step["entries"]
        batched_ae = prepped_step["batched_ae"]
        K = self.exploration_k
        t_ae0 = time.perf_counter()

        if batched_ae is not None and batched_ae.get("ll_stacked") is not None:
            ae_indices = batched_ae["indices"]
            N = batched_ae["N"]
            if pre_z_all is not None:
                z_all = pre_z_all
                ae_encode_s = float(pre_ae_encode_s)
            else:
                noise = batched_ae["noise"]
                with torch.no_grad():
                    if batched_ae["prepped"] is not None:
                        enc_out = self.ae_encoder.encode_prepared(batched_ae["prepped"], noise=noise)
                    elif noise is not None:
                        enc_out = self.ae_encoder(batched_ae["stacked"], noise=noise)
                    else:
                        enc_out = self.ae_encoder(batched_ae["stacked"])
                raw_z = enc_out["z_latent"] if isinstance(enc_out, Mapping) else enc_out
                z_all = torch.as_tensor(raw_z, dtype=torch.float32)
                want_all = (len(ae_indices), N, self.latent_dim)
                if tuple(int(d) for d in z_all.shape) != want_all:
                    raise ValueError(
                        f"Frozen AE encoder returned z_latent with shape {tuple(z_all.shape)}, expected {want_all}."
                    )
                if not bool(z_all.isfinite().all()):
                    raise ValueError("Frozen AE encoder returned non-finite z_latent in batched encode.")
                ae_encode_s = time.perf_counter() - t_ae0

            ll_st = batched_ae["ll_stacked"]
            emit_t = torch.from_numpy(ll_st["emit_ll"][..., None])          # [M_ae, K, N, 1] float64
            t_t = torch.from_numpy(ll_st["t_ll"][:, :, None, None])         # [M_ae, K, 1, 1] float64
            x0_t = torch.from_numpy(ll_st["x0_ll"])                         # [M_ae, K, N, D] float64
            z_t64 = z_all.to(device="cpu", dtype=torch.float64).unsqueeze(1)
            x1_64 = z_t64.mul(emit_t)
            xt_64 = x0_t.mul(1.0 - t_t)
            xt_64.add_(x1_64.mul(t_t))
            xt_64.mul_(emit_t)
            x1_ll_f32 = x1_64.to(torch.float32)
            xt_ll_f32 = xt_64.to(torch.float32)

            if len(ae_indices) == world * mbs and ae_indices == list(range(world * mbs)):
                x1_flat = x1_ll_f32.reshape(world, mbs * K, N, self.latent_dim)
                xt_flat = xt_ll_f32.reshape(world, mbs * K, N, self.latent_dim)
                for r in range(world):
                    rank_bts[r]["x_1"]["local_latents"].copy_(x1_flat[r])
                    rank_bts[r]["x_t"]["local_latents"].copy_(xt_flat[r])
                return xt_ll_f32.reshape(world * mbs * K, N, self.latent_dim), ae_encode_s

            for pos, idx in enumerate(ae_indices):
                r = idx // mbs
                slot = idx % mbs
                rank_bts[r]["x_1"]["local_latents"][slot * K : (slot + 1) * K].copy_(x1_ll_f32[pos])
                rank_bts[r]["x_t"]["local_latents"][slot * K : (slot + 1) * K].copy_(xt_ll_f32[pos])
            xt_all = torch.cat([b["x_t"]["local_latents"] for b in rank_bts], dim=0)
            return xt_all, ae_encode_s

        # Fallback: per-example AE encode (heterogeneous N or non-batched encoder)
        for idx, e in enumerate(entries):
            if e["kind"] != "need_ae_partial":
                continue
            noise = e["ae_noise"]
            with torch.no_grad():
                enc_out = self.ae_encoder(e["bt"], noise=noise) if noise is not None else self.ae_encoder(e["bt"])
            raw_z = enc_out["z_latent"] if isinstance(enc_out, Mapping) else enc_out
            lat_t = torch.as_tensor(raw_z, dtype=torch.float32)
            want_lat = (1, e["N"], self.latent_dim)
            if tuple(int(d) for d in lat_t.shape) != want_lat:
                raise ValueError(
                    f"Frozen AE encoder returned z_latent with shape {tuple(lat_t.shape)}, expected {want_lat}."
                )
            if not bool(lat_t.isfinite().all()):
                raise ValueError(f"Frozen AE encoder returned non-finite z_latent on example {e['ex_name']!r}.")
            lm = e["ll_meta"]
            emit_e = lm["emit_ll"][..., None]
            t_e = lm["t_ll"][:, None, None]
            z_f64 = lat_t.cpu().numpy().astype(np.float64)
            x1_m = z_f64 * emit_e
            xt_m = ((1.0 - t_e) * lm["x0_ll"] + t_e * x1_m) * emit_e
            r = idx // mbs
            slot = idx % mbs
            rank_bts[r]["x_1"]["local_latents"][slot * K : (slot + 1) * K].copy_(torch.from_numpy(x1_m.astype(np.float32)))
            rank_bts[r]["x_t"]["local_latents"][slot * K : (slot + 1) * K].copy_(torch.from_numpy(xt_m.astype(np.float32)))
        ae_encode_s = time.perf_counter() - t_ae0
        xt_all = torch.cat([b["x_t"]["local_latents"] for b in rank_bts], dim=0)
        return xt_all, ae_encode_s

    def finish_many(
        self,
        prepped_step: dict,
    ) -> Tuple[list[Tuple[str, dict, dict, dict, dict]], float]:
        """Run batched AE encoding (on device or host) and finish per-example corruption.

        Returns ``(adapted_items, ae_encode_s)``.
        """
        import torch

        entries = prepped_step["entries"]
        batched_ae = prepped_step["batched_ae"]
        t_ae0 = time.perf_counter()

        if batched_ae is not None:
            ae_indices = batched_ae["indices"]
            N = batched_ae["N"]
            noise = batched_ae["noise"]
            with torch.no_grad():
                if batched_ae["prepped"] is not None:
                    enc_out = self.ae_encoder.encode_prepared(batched_ae["prepped"], noise=noise)
                elif noise is not None:
                    enc_out = self.ae_encoder(batched_ae["stacked"], noise=noise)
                else:
                    enc_out = self.ae_encoder(batched_ae["stacked"])
            raw_z = enc_out["z_latent"] if isinstance(enc_out, Mapping) else enc_out
            z_all = torch.as_tensor(raw_z, dtype=torch.float32)
            want_all = (len(ae_indices), N, self.latent_dim)
            if tuple(int(d) for d in z_all.shape) != want_all:
                raise ValueError(
                    f"Frozen AE encoder returned z_latent with shape {tuple(z_all.shape)}, expected {want_all}."
                )
            if not bool(z_all.isfinite().all()):
                raise ValueError("Frozen AE encoder returned non-finite z_latent in batched encode.")
            for pos, idx in enumerate(ae_indices):
                entries[idx]["lat_t"] = z_all[pos : pos + 1]
                entries[idx]["kind"] = "ready"
        else:
            for e in entries:
                if e["kind"] != "need_ae":
                    continue
                noise = e["ae_noise"]
                with torch.no_grad():
                    enc_out = self.ae_encoder(e["bt"], noise=noise) if noise is not None else self.ae_encoder(e["bt"])
                raw_z = enc_out["z_latent"] if isinstance(enc_out, Mapping) else enc_out
                lat_t = torch.as_tensor(raw_z, dtype=torch.float32)
                want_lat = (1, e["N"], self.latent_dim)
                if tuple(int(d) for d in lat_t.shape) != want_lat:
                    raise ValueError(
                        f"Frozen AE encoder returned z_latent with shape {tuple(lat_t.shape)}, expected {want_lat}."
                    )
                if not bool(lat_t.isfinite().all()):
                    raise ValueError(f"Frozen AE encoder returned non-finite z_latent on example {e['ex_name']!r}.")
                e["lat_t"] = lat_t
                e["kind"] = "ready"

        ae_encode_s = time.perf_counter() - t_ae0

        results: list[Tuple[str, dict, dict, dict, dict]] = []
        for e in entries:
            if e["kind"] == "precorrupted":
                results.append(e["result"])
            else:
                results.append(
                    self._corrupt_one(e["ex_name"], e["bt"], e["meta"], e["rng"], e["ca_t"], e["lat_t"])
                )
        return results, ae_encode_s

    def adapt_batch_many(
        self,
        raw_items: list[Tuple[str, Mapping[str, Any], int, int]],
    ) -> Tuple[list[Tuple[str, dict, dict, dict, dict]], float]:
        """Batch-encode and corrupt ``M`` raw examples in a single AE call (SPMD-native)."""
        return self.finish_many(self.prepare_many(raw_items))

    def next_raw(
        self,
        *,
        step: Optional[int] = None,
        example_idx: Optional[int] = None,
    ) -> Tuple[str, dict, int, int]:
        """Pop the next raw example sequentially (thread-safe prep before parallel ``adapt_batch``)."""
        if not self._raw_queue:
            self._refill_queue()
        ex_name, raw = self._raw_queue.popleft()
        cur_idx = self._consumed_examples if example_idx is None else int(example_idx)
        cur_step = self._step_counter if step is None else int(step)
        self._consumed_examples += 1
        if step is None:
            self._step_counter += 1
        return ex_name, raw, cur_step, cur_idx

    def next_example(
        self,
        *,
        step: Optional[int] = None,
        example_idx: Optional[int] = None,
    ) -> Tuple[str, dict, dict, dict, dict]:
        """Fetch, validate, encode, and dynamically corrupt the next example."""
        ex_name, raw, cur_step, cur_idx = self.next_raw(step=step, example_idx=example_idx)
        return self.adapt_batch(raw, step=cur_step, example_idx=cur_idx, name=ex_name)

    def __iter__(self) -> Iterator[Tuple[str, dict, dict, dict, dict]]:
        return self

    def __next__(self) -> Tuple[str, dict, dict, dict, dict]:
        return self.next_example()


#: Alias for ergonomics (both names exported from ``tt_bio.train``).
PyTorchBatchAdapter = RFD4BatchBridge


class MetricsLogger:
    """Structured JSONL metrics writer for RFD4 training runs.

    Writes one self-contained JSON record per step: step, UTC timestamp, total loss, per-term loss
    components, gradient norms, learning rate, wall-clock step_s, throughput (examples/s), AICLK
    sampled during the step, recycle depth, EMA counter, and master weight digest.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def log_event(self, event: Mapping[str, Any]) -> dict:
        """Append one structured lifecycle event (e.g. ``ring_shrink``) verbatim to JSONL."""
        rec = dict(event)
        rec.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self._fh.write(json.dumps(rec, default=float) + "\n")
        self._fh.flush()
        return rec

    def log(self, row: Mapping[str, Any]) -> dict:
        """Format and append one structured metrics record."""
        step_s = float(row.get("step_s", 0.0) or 0.0)
        world = int(row.get("world", 1) or 1)
        micro_bs = max(1, int(row.get("micro_bs", 1) or 1))
        serial_accum = max(1, int(row.get("serial_accum", 1) or 1))
        examples_per_step = world * micro_bs * serial_accum
        aiclk = row.get("aiclk") or [0, 0]
        rec = {
            "step": int(row.get("step", 0)),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "loss": float(row["loss"]) if row.get("loss") is not None else None,
            "loss_components": dict(row.get("terms") or {}),
            "grad_norm": float(row["grad_norm"]) if row.get("grad_norm") is not None else None,
            "grad_norm_adam": (
                float(row["grad_norm_adam"]) if row.get("grad_norm_adam") is not None else None
            ),
            "grad_norm_muon": (
                float(row["grad_norm_muon"]) if row.get("grad_norm_muon") is not None else None
            ),
            "lr": float(row["lr"]) if row.get("lr") is not None else None,
            "step_s": round(step_s, 4),
            "examples_per_s": round(examples_per_step / step_s, 4) if step_s > 0 else 0.0,
            "aiclk_med": int(row.get("aiclk_med", 0) or 0),
            "aiclk_min": int(aiclk[0]) if len(aiclk) >= 1 else 0,
            "aiclk_max": int(aiclk[1]) if len(aiclk) >= 2 else 0,
            "depth": int(row.get("depth", 0) or 0),
            "ema_n_averaged": (
                int(row["ema_n_averaged"]) if row.get("ema_n_averaged") is not None else None
            ),
            "master_digest": row.get("master_digest"),
            "world": world,
            "rank": int(row.get("rank", 0) or 0),
            "n": int(row.get("n", 0) or 0),
        }
        if row.get("host_world") is not None:
            rec["host_world"] = int(row["host_world"])
        if row.get("host_rank") is not None:
            rec["host_rank"] = int(row["host_rank"])
        if row.get("examples_this_step") is not None:
            ex_step = int(row["examples_this_step"])
            rec["examples_this_step"] = ex_step
            rec["global_examples_per_s"] = round(ex_step / step_s, 4) if step_s > 0 else 0.0
        if row.get("cumulative_examples") is not None:
            rec["cumulative_examples"] = int(row["cumulative_examples"])
        if row.get("consensus_ok") is not None:
            rec["consensus_ok"] = bool(row["consensus_ok"])
        if row.get("post_shrink_consensus_ok") is not None:
            rec["post_shrink_consensus_ok"] = bool(row["post_shrink_consensus_ok"])
        if row.get("skipped_nan"):
            rec["skipped_nan"] = True
            if "nan_local" in row:
                rec["nan_local"] = bool(row["nan_local"])
        if row.get("cond_grad_norms"):
            rec["cond_grad_norms"] = {
                str(k): float(v) for k, v in dict(row["cond_grad_norms"]).items()
            }
        self._fh.write(json.dumps(rec, default=float) + "\n")
        self._fh.flush()
        return rec

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "MetricsLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
