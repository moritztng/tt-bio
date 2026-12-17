#!/usr/bin/env python3
"""Assemble an ESMFold2.1 checkpoint in the layout tt-bio pins, from parts it already has.

ESMFold2.1 is ESMFold2 with a retrained confidence head and nothing else: verified tensor by
tensor, 1695 of 1791 byte-identical with the 96 differing ones all in `confidence_head`
(scripts/hub_shard_tensor_diff.py), on top of the pinned checkpoint being byte-equal to the
re-upload through the layout map (scripts/verify_esmfold2_schema_map.py, 0 mismatches). So the
2.1 checkpoint in the pinned layout is the pinned file with its confidence head replaced, and
that is exactly what loading the 26 GB repo through the map would produce.

  python3 scripts/build_esmfold2_variant.py \
      --base ~/.cache/huggingface/hub/models--biohub--ESMFold2/snapshots/8fc3ff47.../model.safetensors \
      --head /tmp/esmfold2.1-confidence.safetensors --out /tmp/esmfold2.1/model.safetensors
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tt_bio.esmfold2_schema import DEAD, remap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="checkpoint in the pinned layout")
    ap.add_argument("--head", required=True, help="replacement tensors, re-upload layout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="confidence_head.")
    args = ap.parse_args()

    base = load_file(args.base)
    head = load_file(args.head)

    # The replacement arrives in the re-upload layout; invert the map over this prefix.
    old_for_new = {}
    for old in base:
        if old.startswith(args.prefix) and old not in DEAD:
            old_for_new[remap(old)] = old

    unknown = sorted(set(head) - set(old_for_new))
    unfilled = sorted(set(old_for_new) - set(head))
    if unknown or unfilled:
        raise SystemExit("head does not line up with the base: %d unknown %s, %d unfilled %s"
                         % (len(unknown), unknown[:3], len(unfilled), unfilled[:3]))

    changed = kept = 0
    for new_name, array in head.items():
        old_name = old_for_new[new_name]
        if base[old_name].shape != array.shape or base[old_name].dtype != array.dtype:
            raise SystemExit("shape/dtype mismatch at %s -> %s" % (new_name, old_name))
        if (base[old_name] == array).all():
            kept += 1
        else:
            changed += 1
        base[old_name] = array

    dead_present = sorted(d for d in DEAD if d in base)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(base, args.out, metadata={"built_from": args.base, "head": args.head})
    print("wrote %d tensors -> %s" % (len(base), args.out))
    print("  confidence head: %d replaced, %d already equal; %d dead tensors kept from the base %s"
          % (changed, kept, len(dead_present), dead_present))


if __name__ == "__main__":
    main()
