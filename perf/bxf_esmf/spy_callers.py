#!/usr/bin/env python3
"""Who calls the hot leaf? Groups a py-spy speedscope profile's samples by the call site above a
named leaf frame, so a shared helper (ttnn.from_torch, an op decorator) is attributed to the model
code that pays for it instead of to the helper.
"""
import argparse, collections, json, sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", type=Path)
    ap.add_argument("--leaf", required=True, help="substring of the leaf frame name to attribute")
    ap.add_argument("--thread", default="MainThread")
    ap.add_argument("--depth", type=int, default=6, help="frames above the leaf to show")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--skip", action="append", default=["/ttnn/", "/torch/"],
                    help="path fragment of library code to climb past when finding the call site")
    a = ap.parse_args()
    d = json.loads(a.profile.read_text())
    frames = d["shared"]["frames"]

    def lab(i):
        f = frames[i]
        return "{} ({}:{})".format(
            f.get("name", "?"), (f.get("file") or "").split("/")[-1], f.get("line")
        )

    hot = {i for i, f in enumerate(frames) if a.leaf in f.get("name", "")}
    for prof in d["profiles"]:
        if a.thread not in prof.get("name", ""):
            continue
        total = sum(prof["weights"])
        by_site = collections.Counter()
        hit = 0.0
        for stack, w in zip(prof["samples"], prof["weights"]):
            if not stack or stack[-1] not in hot:
                continue
            hit += w
            # climb past frames in the same file as the leaf (ttnn internals) to reach model code
            site = None
            for fr in reversed(stack[:-1]):
                f = frames[fr].get("file") or ""
                if not any(d in f for d in a.skip):
                    site = fr
                    break
            by_site[site if site is not None else stack[0]] += w
        print("=== {}  leaf {!r}: {:.2f}s of {:.2f}s sampled ({:.1f}%)".format(
            prof.get("name"), a.leaf, hit, total, 100.0 * hit / total if total else 0.0))
        for fr, w in by_site.most_common(a.top):
            print("  {:6.2f}%  {:7.2f}s  {}".format(100.0 * w / total, w, lab(fr)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
