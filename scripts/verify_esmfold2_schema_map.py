#!/usr/bin/env python3
"""Prove the pinned ESMFold2 checkpoint and upstream's re-upload are the same weights.

Reads every tensor of the pinned single-file checkpoint from disk, streams shard 1 of the
re-upload once (the other shards hold the bundled ESMC LM, byte-identical across these repos by
hub metadata), and checks each tensor through tt_bio.esmfold2_schema: a renamed tensor must match
byte for byte, a fused one must equal the concatenation of the tensors it splits into, and a
merged pair must equal the tensor it concatenates into.

  python3 scripts/verify_esmfold2_schema_map.py --out /tmp/schema-verify.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tt_bio.esmfold2_schema import build_plan  # noqa: E402

BLOCK = 1 << 23
PIN = ("/home/ttuser/.cache/huggingface/hub/models--biohub--ESMFold2/snapshots/"
       "8fc3ff471022fdce52c77030685eb775de0c00a3/model.safetensors")
REPO = "biohub/ESMFold2"
REV = "8f063b19d1884c0d6ab5906426b0a4134892bafb"


def local_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return head, 8 + n


def remote_header(url):
    def rng(a, b):
        req = urllib.request.Request(
            url, headers={"Range": "bytes=%d-%d" % (a, b), "User-Agent": "tt-bio-weights-audit"})
        return urllib.request.urlopen(req, timeout=120).read()

    n = struct.unpack("<Q", rng(0, 7))[0]
    head = json.loads(rng(8, 8 + n - 1))
    head.pop("__metadata__", None)
    return head, 8 + n


def stream_shard(url, head, offset, keep_names):
    """sha256 per tensor, plus the raw bytes of the few tensors the comparison needs whole."""
    spans = sorted((v["data_offsets"][0], v["data_offsets"][1], k) for k, v in head.items())
    total = spans[-1][1]
    req = urllib.request.Request(
        url, headers={"Range": "bytes=%d-%d" % (offset, offset + total - 1),
                      "User-Agent": "tt-bio-weights-audit"})
    stream = urllib.request.urlopen(req, timeout=300)
    digests, raw, pos = {}, {}, 0
    for start, end, name in spans:
        if start != pos:
            raise IOError("gap in shard layout before %s" % name)
        keep = name in keep_names
        digest, buf, left = hashlib.sha256(), [], end - start
        while left:
            block = stream.read(min(BLOCK, left))
            if not block:
                raise IOError("short read at %s" % name)
            digest.update(block)
            if keep:
                buf.append(block)
            left -= len(block)
        digests[name] = digest.digest()
        if keep:
            raw[name] = b"".join(buf)
        pos = end
        if len(digests) % 300 == 0:
            print("  streamed %d/%d tensors, %.2f GB" % (len(digests), len(spans), pos / 1e9),
                  flush=True)
    return digests, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/schema-verify.json")
    ap.add_argument("--pin", default=PIN)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--shard", default="model-00001-of-00006.safetensors")
    args = ap.parse_args()

    old_head, old_off = local_header(args.pin)
    url = "https://huggingface.co/%s/resolve/%s/%s" % (args.repo, args.revision, args.shard)
    new_head, new_off = remote_header(url)
    plan = build_plan(old_head, new_head)
    print("plan: %d renames, %d split, %d merged, %d dead"
          % (len(plan["rename"]), len(plan["split"]), len(plan["merge"]), len(plan["dead"])),
          flush=True)

    want = {p for parts in plan["split"].values() for p in parts} | set(plan["merge"])
    digests, raw = stream_shard(url, new_head, new_off, want)

    bad, checked = [], 0
    with open(args.pin, "rb") as handle:
        def old_bytes(name):
            start, end = old_head[name]["data_offsets"]
            handle.seek(old_off + start)
            return handle.read(end - start)

        for old_name, new_name in plan["rename"].items():
            checked += 1
            if hashlib.sha256(old_bytes(old_name)).digest() != digests[new_name]:
                bad.append(["rename", old_name, new_name])
        for old_name, parts in plan["split"].items():
            checked += 1
            joined = b"".join(raw[p] for p in parts)
            if hashlib.sha256(old_bytes(old_name)).digest() != hashlib.sha256(joined).digest():
                bad.append(["split", old_name, parts])
        for target, parts in plan["merge"].items():
            checked += len(parts)
            joined = b"".join(old_bytes(parts[i]) for i in sorted(parts))
            if hashlib.sha256(joined).digest() != hashlib.sha256(raw[target]).digest():
                bad.append(["merge", target, [parts[i] for i in sorted(parts)]])

    result = {"pin": args.pin, "repo": "%s@%s" % (args.repo, args.revision), "shard": args.shard,
              "old_tensors": len(old_head), "new_tensors": len(new_head), "checked": checked,
              "dead_skipped": plan["dead"], "mismatches": bad}
    with open(args.out, "w") as out:
        json.dump(result, out, indent=1)
    print("checked %d of %d pinned tensors (%d dead skipped); mismatches %d"
          % (checked, len(old_head), len(plan["dead"]), len(bad)))
    for entry in bad[:10]:
        print("  MISMATCH", entry)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
