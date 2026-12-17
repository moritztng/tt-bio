"""Build an ESMFold2 variant checkpoint from the parts a host already has.

ESMFold2.1 is ESMFold2 with a retrained confidence head and nothing else. That is not taken
from the model card, it is measured: streaming both repos shard by shard and hashing every
tensor, 1695 of the 1791 tensors in shard 1 are byte-identical and the 96 that differ are all
``confidence_head.*`` (``scripts/hub_shard_tensor_diff.py``), and the checkpoint tt-bio pins is
byte-equal to the re-upload through the layout map (``scripts/verify_esmfold2_schema_map.py``,
1590 tensors checked, 0 mismatches).

Upstream publishes 2.1 only in the post-2026-09-14 packaging: six shards, an HF-native config,
and a second copy of ESMC-6B bundled in, 26.32 GB in total. 29.7 MB of that is new. So rather
than make every user download 26.32 GB per variant, or republish Biohub's weights under our own
account, the checkpoint is assembled here from two pinned things:

    the ESMFold2 checkpoint tt-bio already pins        1.35 GB, usually already on disk
  + the confidence head, range-read out of 2.1's shard   29.7 MB
  ---------------------------------------------------------------
    the 2.1 checkpoint in the layout the loader reads   1.38 GB

Both sides are pinned revisions, so the identity this rests on cannot change under us without
the pin changing, and `HF_REVISIONS` is what makes that true.
"""

from __future__ import annotations

import json
import struct
import urllib.request
from pathlib import Path

__all__ = ["fetch_tensor_subset", "assemble_variant", "shard_header", "CONFIDENCE_HEAD"]

CONFIDENCE_HEAD = "confidence_head."

#: safetensors dtype tags to numpy dtypes, for the subset we actually meet in these
#: checkpoints. An unknown tag raises rather than guessing a width.
_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": None,
           "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8",
           "U8": "uint8", "BOOL": "bool"}

_UA = "tt-bio-weights"
_TIMEOUT = 300


def _range(url: str, start: int, end: int) -> bytes:
    """Bytes ``[start, end]`` of ``url``. Inclusive at both ends, like HTTP."""
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as fh:
        blob = fh.read()
    want = end - start + 1
    if len(blob) != want:
        # A server that ignores Range answers 200 with the whole file; a 4.9 GB shard read
        # into memory is the failure mode this check exists to prevent.
        raise RuntimeError(f"{url} answered {len(blob)} bytes for a {want}-byte range request; "
                           f"the origin does not honour Range")
    return blob


def _get(url: str, limit: int) -> bytes:
    """A whole small file, refusing anything over ``limit``.

    Not a range request: a range wider than the file is answered with the file, which is
    correct of the server and indistinguishable from an origin that ignores Range, so the
    strict length check in ``_range`` cannot be applied to a read whose length is not known
    up front.
    """
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as fh:
        blob = fh.read(limit + 1)
    if len(blob) > limit:
        raise RuntimeError(f"{url} is larger than the {limit} bytes expected of it")
    return blob


def shard_header(url: str) -> tuple[dict, int]:
    """The safetensors header of ``url`` and the offset its data section starts at."""
    n = struct.unpack("<Q", _range(url, 0, 7))[0]
    head = json.loads(_range(url, 8, 8 + n - 1))
    head.pop("__metadata__", None)
    return head, 8 + n


def _hub_url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"


def _shard_for(repo: str, revision: str, prefix: str) -> str:
    """Which shard of ``repo`` holds the tensors under ``prefix``.

    Read from the repo's own index rather than hardcoded: a re-publish that re-shards the
    model must not silently send us at the wrong file, and the index is 240 KB.
    """
    index = json.loads(_get(_hub_url(repo, revision, "model.safetensors.index.json"),
                            1 << 24).decode())["weight_map"]
    shards = {v for k, v in index.items() if k.startswith(prefix)}
    if not shards:
        raise RuntimeError(f"no tensor under {prefix!r} in {repo}@{revision}")
    if len(shards) > 1:
        raise RuntimeError(f"{prefix!r} is spread over {len(shards)} shards of {repo}@{revision} "
                           f"({sorted(shards)}); this builder reads one")
    return shards.pop()


def fetch_tensor_subset(repo: str, revision: str, prefix: str, out: Path) -> Path:
    """Write the tensors of ``repo@revision`` whose names start with ``prefix`` to ``out``.

    Contiguous tensors are coalesced into one request, so the 97-tensor confidence head costs
    a handful of round trips rather than 97. Nothing but those tensors is transferred.
    """
    import numpy as np
    from safetensors.numpy import save_file

    shard = _shard_for(repo, revision, prefix)
    url = _hub_url(repo, revision, shard)
    head, base = shard_header(url)
    want = sorted(k for k in head if k.startswith(prefix))
    if not want:
        raise RuntimeError(f"no tensor under {prefix!r} in {shard} of {repo}@{revision}")

    spans = sorted((head[k]["data_offsets"][0], head[k]["data_offsets"][1], k) for k in want)
    runs, cur = [], [spans[0]]
    for span in spans[1:]:
        if span[0] == cur[-1][1]:
            cur.append(span)
        else:
            runs.append(cur)
            cur = [span]
    runs.append(cur)

    tensors = {}
    for run in runs:
        blob = _range(url, base + run[0][0], base + run[-1][1] - 1)
        origin = run[0][0]
        for start, end, name in run:
            entry = head[name]
            dtype = _DTYPES.get(entry["dtype"])
            if dtype is None:
                raise RuntimeError(f"{name} in {repo}@{revision} is {entry['dtype']}, which this "
                                   f"builder cannot carry through numpy")
            raw = blob[start - origin:end - origin]
            tensors[name] = np.frombuffer(raw, dtype=dtype).reshape(entry["shape"]).copy()

    out.parent.mkdir(parents=True, exist_ok=True)
    # One metadata key, holding JSON, rather than one key per field. safetensors carries
    # `__metadata__` through a Rust HashMap, whose iteration order is randomised per process:
    # two keys came out in either order and the same fetch produced two different files. One
    # key cannot be reordered, so the output is byte-reproducible and a sha256 can be pinned
    # against it. Nothing here is host-specific, so two hosts on the same pinned revision
    # write the same bytes.
    provenance = json.dumps({"prefix": prefix, "shard": shard, "source": f"{repo}@{revision}"},
                            sort_keys=True, separators=(",", ":"))
    save_file(tensors, str(out), metadata={"tt_bio": provenance})
    return out


def assemble_variant(base_checkpoint: Path, head: Path, out: Path, *,
                     prefix: str = CONFIDENCE_HEAD) -> dict:
    """Write ``base_checkpoint`` with the tensors under ``prefix`` replaced by ``head``.

    ``head`` arrives in the published (re-upload) naming, so the layout map is inverted over
    this prefix to find each tensor's name in the pinned layout. A head that does not line up
    with the base exactly, in names, shapes and dtypes, is an error: a partially replaced
    confidence head would load fine and be quietly wrong, which is the one failure this whole
    path has to not have.
    """
    from safetensors.numpy import load_file, save_file

    from tt_bio.esmfold2_schema import DEAD, remap

    base = load_file(str(base_checkpoint))
    new = load_file(str(head))

    old_for_new = {remap(k): k for k in base if k.startswith(prefix) and k not in DEAD}
    unknown = sorted(set(new) - set(old_for_new))
    unfilled = sorted(set(old_for_new) - set(new))
    if unknown or unfilled:
        raise RuntimeError(
            f"the {prefix} tensors in {head.name} do not line up with {base_checkpoint.name}: "
            f"{len(unknown)} not in the base {unknown[:3]}, {len(unfilled)} not supplied "
            f"{unfilled[:3]}")

    replaced = equal = 0
    for new_name, array in new.items():
        old_name = old_for_new[new_name]
        have = base[old_name]
        if have.shape != array.shape or have.dtype != array.dtype:
            raise RuntimeError(f"{new_name} is {array.dtype}{list(array.shape)} but the base's "
                               f"{old_name} is {have.dtype}{list(have.shape)}")
        if (have == array).all():
            equal += 1
        else:
            replaced += 1
        base[old_name] = array

    # The four tensors the reference declares but never calls are kept from the base: a strict
    # load wants them present, and the published head does not carry them.
    dead = sorted(d for d in DEAD if d in base)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(base, str(out), metadata={"built_by": "tt_bio.esmfold2_variant"})
    return {"tensors": len(base), "replaced": replaced, "already_equal": equal, "dead_kept": dead}
