"""Checkpoints: the adapter round-trip, and the ``Checkpointer`` that owns the cadence.

Tier 2. ``save_adapter``/``load_adapter`` are the raw round-trip; ``Checkpointer`` is the
thing a loop holds, because "every N steps, keep the best K, write provenance beside it" is
bookkeeping every training loop reinvents and gets subtly wrong.

The MASTER is what gets saved, never the bf16 weight the device holds. The master is the
authoritative value and the device copy is a rounded view of it, so saving the view loses
exactly the low bits the master exists to keep and a save/reload cycle quietly decays the
adapter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

from .optim import AdamW
from .tensors import to_device

if TYPE_CHECKING:
    from .. import autograd as ag

__all__ = ["Checkpointer", "save_adapter", "load_adapter", "export_ema_inference_checkpoint"]


_SPLIT = "|"


def save_adapter(path, opt: AdamW, *, meta: Optional[dict] = None) -> None:
    """Write the fp32 masters plus the optimizer state (Adam moments, Muon momentum) to one safetensors file.

    The MASTER is what gets saved, not the bf16 weight the device holds: the master is the
    authoritative value and the device copy is a rounded view of it. Saving the rounded
    view would lose exactly the low bits the master exists to keep, so a save/reload cycle
    would quietly decay the adapter.
    """
    from safetensors.numpy import save_file
    # A sharded optimizer gathers its state here (a collective: every rank saves at the
    # same step), so every rank writes the same complete file and it resumes at any width.
    # Adam parameters carry exp_avg/exp_avg_sq, Muon ones their momentum_buffer.
    host_master = opt.host_master() if hasattr(opt, "host_master") else opt.master
    tensors = {f"master{_SPLIT}{name}": arr for name, arr in host_master.items()}
    for fam, arrs in opt.state_families().items():
        tensors.update({f"{fam}{_SPLIT}{name}": arr for name, arr in arrs.items()})
    header = {"optimizer": json.dumps(opt.state_dict()),
              "tt_bio_adapter": "1"}
    if meta:
        header["meta"] = json.dumps(meta)
    # Written beside, fsynced and renamed into place: a host reset in the middle of a save
    # otherwise leaves a truncated newest file, and ``Checkpointer.latest`` resumes from it.
    import os
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        save_file(tensors, str(tmp), metadata=header)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_adapter(path, params: Dict[str, ag.Tensor], device, *, opt: Optional[AdamW] = None):
    """Load an adapter into ``params`` (and optionally an optimizer's moments).

    Returns the saved metadata dict. Every name in ``params`` must be present in the file
    and no extras are tolerated: a silently partial load is how a reload reproduces the
    BASE model's loss and gets read as "the fine-tune did nothing".
    """
    from safetensors.numpy import load_file
    import numpy as np
    blob = load_file(str(path))
    have = {k.split(_SPLIT, 1)[1] for k in blob if k.startswith(f"master{_SPLIT}")}
    want = set(params)
    if have != want:
        raise ValueError(f"adapter/parameter mismatch: missing {sorted(want - have)}, "
                         f"unexpected {sorted(have - want)}")
    if opt is not None and hasattr(opt, "load_host_state"):
        # Device-resident optimizer (DeviceOptimizer): reload masters, moments and EMA onto card.
        lost = [n for n in getattr(opt, "muon_names", ()) if f"momentum_buffer{_SPLIT}{n}" not in blob]
        if lost:
            raise ValueError(f"{path}: no Muon momentum for {len(lost)} parameter(s) (e.g. {lost[0]}); "
                             f"it was saved by a run without Muon, and resuming would zero it")
        masters = {name: blob[f"master{_SPLIT}{name}"].astype(np.float32) for name in params}
        fams = {}
        for fam in ("exp_avg", "exp_avg_sq", "momentum_buffer", "ema_shadow"):
            found = {name: blob[f"{fam}{_SPLIT}{name}"].astype(np.float32)
                     for name in params if f"{fam}{_SPLIT}{name}" in blob}
            if found:
                fams[fam] = found
        opt.load_host_state(masters, fams)
    else:
        for name, t in params.items():
            arr = blob[f"master{_SPLIT}{name}"].astype(np.float32)
            if hasattr(t, "write"):   # a `bridge.HostParam`: the host tensor the forward reads, updated in place
                t.write(arr)
            else:
                t.value = to_device(arr, device, dtype=t.value.dtype)
            if opt is not None:
                opt.master[name] = arr.copy()
                for fam in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                    if f"{fam}{_SPLIT}{name}" in blob:
                        getattr(opt, fam)[name] = blob[f"{fam}{_SPLIT}{name}"].astype(np.float32).copy()
                if getattr(opt, "ema", None) is not None and f"ema_shadow{_SPLIT}{name}" in blob:
                    opt.ema.shadow[name] = blob[f"ema_shadow{_SPLIT}{name}"].astype(np.float32).copy()
        if opt is not None:
            # A Muon resume from a file without momentum would restart Muon at zero and quietly
            # take a different step than the unbroken run.
            lost = [n for n in getattr(opt, "muon_names", ()) if f"momentum_buffer{_SPLIT}{n}" not in blob]
            if lost:
                raise ValueError(f"{path}: no Muon momentum for {len(lost)} parameter(s) (e.g. {lost[0]}); "
                                 f"it was saved by a run without Muon, and resuming would zero it")
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n))
    md = header.get("__metadata__", {})
    if opt is not None and "optimizer" in md:
        opt.load_state_dict(json.loads(md["optimizer"]))
    if opt is not None:
        opt.drop_unowned()
    return json.loads(md["meta"]) if "meta" in md else {}


# --------------------------------------------------------------------- the cadence

@dataclass
class Checkpointer:
    """Write an adapter every ``every`` steps, keep the best ``keep`` by a metric.

    ``lower_is_better`` is required to be stated rather than guessed from the metric's name.
    A checkpointer that infers direction from whether the key contains "loss" keeps the worst
    K checkpoints the first time someone passes an accuracy, and the run that discovers it is
    the one that needed the checkpoint.

    Provenance is written beside every checkpoint, not optionally. ``save()`` takes the record
    :func:`tt_bio.train.provenance.record` produces and stores it in the safetensors header,
    so a checkpoint found on disk a month later still names the clock, the seed and the sha it
    came from.
    """

    dir: Path
    every: int = 100
    keep: int = 3
    metric: str = "loss"
    lower_is_better: bool = True
    prefix: str = "adapter"
    written: list = field(default_factory=list)
    pinned: list = field(default_factory=list)

    def __post_init__(self):
        self.dir = Path(self.dir)
        if self.every < 1:
            raise ValueError(f"every must be at least 1, got {self.every}")
        if self.keep < 1:
            raise ValueError(f"keep must be at least 1, got {self.keep}")

    def due(self, step: int) -> bool:
        return step > 0 and step % self.every == 0

    def save(self, step: int, opt: AdamW, *, metrics: Optional[dict] = None,
             provenance: Optional[dict] = None, force: bool = False) -> Optional[Path]:
        """Write if due. Returns the path written, or ``None`` when it was not due.

        The metric is read out of ``metrics`` and stored in the header rather than encoded in
        the filename. A filename is the wrong place for a float: it gets truncated, it gets
        sorted as a string, and it cannot carry which metric it was.
        """
        if not (force or self.due(step)):
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{self.prefix}-{step:08d}.safetensors"
        score = None if metrics is None else metrics.get(self.metric)
        meta = {"step": step, "metric": self.metric, "score": score,
                "metrics": metrics or {}, "provenance": provenance or {}}
        save_adapter(path, opt, meta=meta)
        self.written.append({"path": path, "step": step, "score": score})
        self._prune()
        return path

    def pin(self, step: int) -> Optional[Path]:
        """Exempt the newest checkpoint at or before ``step`` from pruning, for good.

        A long run keeps a small ring to resume from, but a step it may later need to replay
        (a loss spike) is gone from that ring 30 steps on. Pinning the checkpoint the step
        started from keeps exactly what the replay needs and nothing else. Returns the pinned
        path, or ``None`` when no checkpoint precedes ``step``.
        """
        before = [w for w in self.written if w["step"] <= step]
        if not before:
            return None
        w = before[-1]
        self.written.remove(w)
        self.pinned.append(w)
        return Path(w["path"])

    @property
    def weights(self) -> Path:
        """Where a weights run leaves its trained weights in the model's own checkpoint format.

        The adapter files beside it resume a run; this is the file a model loads, and
        ``tt-bio predict --checkpoint`` takes.
        """
        return self.dir / "weights.pt"

    def latest(self) -> Optional[Path]:
        """The newest checkpoint on disk, written by this run or an earlier one."""
        found = sorted(self.dir.glob(f"{self.prefix}-*.safetensors"))
        return found[-1] if found else None

    def best(self) -> Optional[dict]:
        scored = [w for w in self.written if w["score"] is not None]
        if not scored:
            return None
        return min(scored, key=lambda w: w["score"] if self.lower_is_better else -w["score"])

    def _prune(self) -> None:
        """Delete everything outside the best ``keep``, and never the newest.

        The newest is retained whatever it scores, because a run that is interrupted resumes
        from the last checkpoint and not from the best one. Keeping only the best K loses the
        ability to resume from where the run actually is.
        """
        if len(self.written) <= self.keep:
            return
        newest = self.written[-1]
        scored = [w for w in self.written if w["score"] is not None and w is not newest]
        unscored = [w for w in self.written if w["score"] is None and w is not newest]
        scored.sort(key=lambda w: w["score"] if self.lower_is_better else -w["score"])
        survivors = [newest] + scored[:max(self.keep - 1, 0)]
        # An unscored checkpoint cannot be compared, so it is kept only if there is room after
        # the scored ones. Dropping it silently would make `keep` mean something different on
        # a run that passes no metrics.
        room = self.keep - len(survivors)
        survivors += unscored[-room:] if room > 0 else []
        keepset = {id(w) for w in survivors}
        for w in list(self.written):
            if id(w) not in keepset:
                Path(w["path"]).unlink(missing_ok=True)
                self.written.remove(w)


def _read_safetensors_metadata(path: Path) -> dict:
    """Read only the JSON ``__metadata__`` header from a safetensors file."""
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n))
    return dict(header.get("__metadata__", {}) or {})


def export_ema_inference_checkpoint(
    src_path,
    dst_path,
    *,
    dtype: str = "bf16",
    prefer_ema: bool = True,
    sanitize_meta: bool = True,
    extra_meta: Optional[dict] = None,
) -> dict:
    """Strip optimizer state from a training checkpoint and write an inference-only EMA checkpoint.

    Reads ``master|*`` (preferring ``ema_shadow|*`` when ``prefer_ema=True`` and present), drops all
    optimizer state (``exp_avg|*``, ``exp_avg_sq|*``, ``momentum_buffer|*``), casts to ``bf16``
    (~360 MB for RFD4) or ``fp32`` (~714 MB), and writes atomically (tmp + fsync + replace). The
    resulting file is directly loadable by ``tt-bio design --model rfd4 --checkpoint <dst_path>``.

    When ``sanitize_meta=True`` (default), provenance, optimizer config, and host paths are omitted
    from the safetensors header; only safe scalar fields (``step``, ``metric``, ``score``) are kept.
    """
    import os
    import torch
    from safetensors.torch import load_file, save_file

    dtype_key = str(dtype).lower()
    if dtype_key in ("bf16", "bfloat16"):
        target_dtype = torch.bfloat16
        dtype_label = "bf16"
    elif dtype_key in ("fp32", "float32"):
        target_dtype = torch.float32
        dtype_label = "fp32"
    else:
        raise ValueError(f"unsupported export dtype {dtype!r}; expected 'bf16' or 'fp32'")

    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"training checkpoint not found: {src}")

    blob = load_file(str(src))
    master_prefix = f"master{_SPLIT}"
    ema_prefix = f"ema_shadow{_SPLIT}"
    master_names = sorted(k[len(master_prefix):] for k in blob if k.startswith(master_prefix))
    if not master_names:
        raise ValueError(f"{src} has no 'master|*' tensors; not a tt-bio training checkpoint")

    out_tensors = {}
    n_ema = 0
    for name in master_names:
        ema_key = f"{ema_prefix}{name}"
        if prefer_ema and ema_key in blob:
            tensor = blob[ema_key]
            n_ema += 1
        else:
            tensor = blob[f"{master_prefix}{name}"]
        out_tensors[f"{master_prefix}{name}"] = tensor.to(dtype=target_dtype).contiguous()

    src_md = _read_safetensors_metadata(src)
    src_meta = {}
    if "meta" in src_md:
        try:
            src_meta = json.loads(src_md["meta"])
        except (ValueError, TypeError):
            src_meta = {}

    header: Dict[str, str] = {
        "tt_bio_adapter": "1",
        "tt_bio_ema_infer": "1",
        "dtype": dtype_label,
        "ema_source": "ema_shadow" if n_ema > 0 else "master",
        "n_tensors": str(len(out_tensors)),
        "n_ema_tensors": str(n_ema),
    }

    safe_meta: Dict[str, object] = {}
    if isinstance(src_meta, dict):
        for k in ("step", "metric", "score"):
            v = src_meta.get(k)
            if v is None or isinstance(v, (int, float, bool)):
                safe_meta[k] = v
            elif isinstance(v, str) and not sanitize_meta:
                safe_meta[k] = v
            elif k == "metric" and isinstance(v, str) and len(v) <= 64 and "/" not in v and "\\" not in v:
                safe_meta[k] = v
        if not sanitize_meta and "metrics" in src_meta:
            safe_meta["metrics"] = src_meta["metrics"]
    if extra_meta:
        for k, v in extra_meta.items():
            if isinstance(v, (int, float, bool)) or v is None:
                safe_meta[str(k)] = v
            elif isinstance(v, str):
                safe_meta[str(k)] = v
    if safe_meta:
        header["meta"] = json.dumps(safe_meta)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        save_file(out_tensors, str(tmp), metadata=header)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    fd = os.open(dst.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

    src_bytes = src.stat().st_size
    dst_bytes = dst.stat().st_size
    return {
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "ratio": round(src_bytes / dst_bytes, 3) if dst_bytes > 0 else 0.0,
        "dtype": dtype_label,
        "n_tensors": len(out_tensors),
        "n_ema_tensors": n_ema,
        "step": safe_meta.get("step"),
    }
