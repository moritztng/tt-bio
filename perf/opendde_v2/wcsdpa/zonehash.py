#!/usr/bin/env python3
"""Card-free preflight for a zone run: does this tree PATH make two kernel zones share a profiler hash?

The device profiler keys a zone by a 16-bit hash of "name,file,line,KERNEL_PROFILER" with the absolute source path
in it (tt_metal/impl/profiler/profiler.cpp, hash16CT), and throws "Source location hashes are colliding" at the
first read when two zones of one build collide. So the same kernel passes under one checkout directory and fails
every arm under another: tree-92ba03aee put Softmax(Q@KT) and TA_RSUM on one hash and zone run 2 lost its window.
Exit 1 names the pair; export the tree under another directory name and run again.

    python3 perf/opendde_v2/wcsdpa/zonehash.py TREE
"""
import re, sys
from pathlib import Path


def h16(s):
    r = 2166136261
    for ch in s.encode():
        r = ((r ^ ch) * 16777619) & 0xFFFFFFFF
    return (r ^ (r >> 16)) & 0xFFFF


def main(tree):
    seen, bad = {}, []
    for f in sorted((Path(tree).resolve() / "tt_bio/kernels/triatt_sdpa").rglob("*.[ch]*")):
        for n, line in enumerate(f.read_text().splitlines(), 1):
            for name in re.findall(r'\b(?:TZONE\(|\w*DeviceZoneScopedN\((?:\w+, )?)"([^"]+)"\)', line):
                loc = f"{name},{f},{n},KERNEL_PROFILER"
                if seen.setdefault(h16(loc), loc) != loc:
                    bad.append((seen[h16(loc)], loc))
    for a, b in bad:
        print(f"collision:\n  {a}\n  {b}")
    print(f"{len(seen)} zones, {len(bad)} collisions under {Path(tree).resolve()}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
