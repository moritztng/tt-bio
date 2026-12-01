"""Golden capture library for the upstream OpenDDE v2 reference (row opendde-v2-ref). CONFIDENTIAL.

Model-agnostic: hooks modules by class or qualified-name suffix and writes one .pt per
capture (args, kwargs, output, optional float64 output) plus a JSONL record. The
model-specific part lives in runner.py (load + run one feature), written once recon
pins the upstream drop. Derived from rfd4-ref's harness.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _describe(obj, depth: int = 0):
    """Shape/dtype description of an arbitrarily nested arg tree."""
    if isinstance(obj, torch.Tensor):
        return {"t": "tensor", "shape": list(obj.shape), "dtype": str(obj.dtype)}
    if depth > 3:
        return {"t": type(obj).__name__}
    if isinstance(obj, (list, tuple)):
        return [_describe(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {k: _describe(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (int, float, bool, str)) or obj is None:
        return obj
    return {"t": type(obj).__name__}


def _to_f64(obj, depth: int = 0):
    """Cast every floating tensor in an arg tree to float64, leave the rest alone."""
    if isinstance(obj, torch.Tensor):
        return obj.double() if obj.is_floating_point() else obj
    if depth > 3:
        return obj
    if isinstance(obj, tuple):
        return tuple(_to_f64(x, depth + 1) for x in obj)
    if isinstance(obj, list):
        return [_to_f64(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_f64(v, depth + 1) for k, v in obj.items()}
    return obj


def _detach(obj, depth: int = 0):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if depth > 3:
        return None
    if isinstance(obj, (list, tuple)):
        return [_detach(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (int, float, bool, str)) or obj is None:
        return obj
    return None


class CapturesComplete(Exception):
    """Raised to end generation once every hooked module has its golden."""


class Capturer:
    """Hooks selected submodules and writes <out>/<feature>/<slug>.pt per capture."""

    def __init__(self, out_dir: Path, feature: str, seed: int, sha: str,
                 classes: list[str], per_module: int, records: Path, f64: bool = False,
                 stop_when_done: bool = False, device: str = "cpu"):
        self.dir = out_dir / feature
        self.device = device
        self.dir.mkdir(parents=True, exist_ok=True)
        self.feature = feature
        self.seed = seed
        self.sha = sha
        self.classes = set(classes)
        self.per_module = per_module
        self.records = records
        self.f64 = f64
        self.stop_when_done = stop_when_done
        self.sampler_done = True  # set False by the runner while steps are still owed
        self.overrides: list[str] = []
        self.counts: dict[str, int] = {}
        self.sampled: dict[str, list[str]] = {}
        self.handles: list = []

    def attach_names(self, model: torch.nn.Module, suffixes: list[str]) -> int:
        """Hook modules by qualified-name suffix, for the parts that are a bare nn.Sequential
        and so cannot be selected by class: the decoder's residue head (logit_linear),
        structure head (struct_linear) and atom-presence head (atom_presence_linear)."""
        n = 0
        for name, mod in model.named_modules():
            if any(name.endswith(s) for s in suffixes):
                self.handles.append(mod.register_forward_hook(self._make_hook(name), with_kwargs=True))
                self.sampled.setdefault(type(mod).__name__, []).append(name)
                n += 1
        return n

    def attach(self, model: torch.nn.Module, per_class: int = 0) -> int:
        """Hook the selected classes. `per_class` > 0 samples that many module instances
        evenly across each class's ordered list (a 26-block stack costs ~9 MB a block, so
        the set is pruned by sampling blocks, never by dropping a class or a feature)."""
        by_class: dict[str, list] = {}
        for name, mod in model.named_modules():
            cls = type(mod).__name__
            if cls in self.classes:
                by_class.setdefault(cls, []).append((name, mod))
        n = 0
        for cls, items in by_class.items():
            if per_class and len(items) > per_class:
                step = (len(items) - 1) / (per_class - 1) if per_class > 1 else 1
                keep = sorted({round(i * step) for i in range(per_class)})
                items = [items[i] for i in keep]
            self.sampled[cls] = [name for name, _ in items]
            for name, mod in items:
                self.handles.append(mod.register_forward_hook(self._make_hook(name), with_kwargs=True))
                n += 1
        return n

    def detach_all(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def save_blob(self, slug: str, payload: dict, cls: str, module: str, call: int,
                  extra: dict | None = None) -> None:
        """Write one capture that did not come from a module hook (sampler state, features)."""
        path = self.dir / f"{slug}.pt"
        payload = {"feature": self.feature, "seed": self.seed, "upstream_sha": self.sha, **payload}
        torch.save(payload, path)
        rec = {
            "feature": self.feature, "module": module, "cls": cls, "call": call,
            "seed": self.seed, "upstream_sha": self.sha, "dtype": "float32", "device": self.device,
            "path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path),
            "overrides": self.overrides,
            "in_args": None, "in_kwargs": _describe(payload.get("batch")),
            "out": _describe(payload.get("output")), "f64": False, "f64_error": None,
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if extra:
            rec.update(extra)
        with self.records.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _make_hook(self, name: str):
        def hook(mod, args, kwargs, output):
            key = f"{type(mod).__name__}:{name}"
            idx = self.counts.get(key, 0)
            if idx >= self.per_module:
                self.counts[key] = idx + 1
                return
            self.counts[key] = idx + 1
            slug = f"{key.replace(':', '__').replace('.', '_')}__call{idx}"
            path = self.dir / f"{slug}.pt"
            payload = {
                "feature": self.feature,
                "module": name,
                "cls": type(mod).__name__,
                "call": idx,
                "seed": self.seed,
                "upstream_sha": self.sha,
                "args": _detach(args),
                "kwargs": _detach(kwargs),
                "output": _detach(output),
            }
            f64_err = None
            if self.f64:
                try:
                    import copy

                    ref = copy.deepcopy(mod).double().eval()
                    with torch.no_grad():
                        out64 = ref(*_to_f64(args), **_to_f64(kwargs))
                    payload["output_f64"] = _detach(out64)
                    del ref
                except Exception as exc:  # a module the reference cannot run in float64
                    f64_err = f"{type(exc).__name__}: {exc}"[:300]
            torch.save(payload, path)
            rec = {
                "feature": self.feature,
                "module": name,
                "cls": type(mod).__name__,
                "call": idx,
                "seed": self.seed,
                "upstream_sha": self.sha,
                "dtype": "float32",
                "device": self.device,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "in_args": _describe(args),
                "in_kwargs": _describe(kwargs),
                "out": _describe(output),
                "f64": bool(self.f64 and f64_err is None),
                "f64_error": f64_err,
                "overrides": self.overrides,
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            with self.records.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if self.stop_when_done and self.sampler_done and len(self.counts) == len(self.handles) \
                    and all(v >= self.per_module for v in self.counts.values()):
                raise CapturesComplete

        return hook
