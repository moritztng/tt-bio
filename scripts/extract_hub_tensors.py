#!/usr/bin/env python3
"""Pull a named subset of tensors out of a hub safetensors shard, without the shard.

ESMFold2.1 is a 26 GB repo whose only new information is a 29.7 MB confidence head: every other
tensor is byte-equal to the checkpoint tt-bio already pins (scripts/verify_esmfold2_schema_map.py,
1590 of 1594 tensors, 0 mismatches). Range-requesting the tensors that actually differ keeps the
fetch proportional to the new information.

  python3 scripts/extract_hub_tensors.py --repo biohub/ESMFold2.1 --revision af73f4eb... \
      --prefix confidence_head. --out /tmp/esmfold2.1-confidence.safetensors
"""
from __future__ import annotations

import argparse
import json
import struct
import urllib.request

import numpy as np
from safetensors.numpy import save_file

DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32,
          "BOOL": np.bool_}


def _range(url, start, end):
    req = urllib.request.Request(
        url, headers={"Range": "bytes=%d-%d" % (start, end), "User-Agent": "tt-bio-weights-audit"})
    return urllib.request.urlopen(req, timeout=300).read()


def header(url):
    n = struct.unpack("<Q", _range(url, 0, 7))[0]
    head = json.loads(_range(url, 8, 8 + n - 1))
    head.pop("__metadata__", None)
    return head, 8 + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--shard", default="model-00001-of-00006.safetensors")
    ap.add_argument("--prefix", required=True, help="tensor-name prefix to extract")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    url = "https://huggingface.co/%s/resolve/%s/%s" % (args.repo, args.revision, args.shard)
    head, base = header(url)
    want = sorted(k for k in head if k.startswith(args.prefix))
    if not want:
        raise SystemExit("no tensor starts with %r in %s" % (args.prefix, url))

    # Contiguous runs become one request, so 97 tensors cost a handful of round trips.
    spans = sorted((head[k]["data_offsets"][0], head[k]["data_offsets"][1], k) for k in want)
    runs, cur = [], [spans[0]]
    for span in spans[1:]:
        if span[0] == cur[-1][1]:
            cur.append(span)
        else:
            runs.append(cur)
            cur = [span]
    runs.append(cur)

    out, total = {}, 0
    for run in runs:
        blob = _range(url, base + run[0][0], base + run[-1][1] - 1)
        origin = run[0][0]
        for start, end, name in run:
            entry = head[name]
            raw = blob[start - origin:end - origin]
            arr = np.frombuffer(raw, dtype=DTYPES[entry["dtype"]]).reshape(entry["shape"])
            out[name] = arr.copy()
            total += len(raw)
    save_file(out, args.out, metadata={"source": "%s@%s" % (args.repo, args.revision),
                                       "shard": args.shard, "prefix": args.prefix})
    print("wrote %d tensors, %.1f MB, in %d request(s) -> %s"
          % (len(out), total / 1e6, len(runs), args.out))


if __name__ == "__main__":
    main()
