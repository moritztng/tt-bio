#!/usr/bin/env python3
"""Aggregate a py-spy speedscope profile (sampled format) into self and total time per frame.

CPU attribution survives a loaded box, so this reads the host lane even when the box is co-tenanted.
Stacks are root-first, leaf-last. Self time is the leaf; total time counts a frame once per sample.
"""
import argparse, collections, json, sys
from pathlib import Path


def label(frames, i):
    f = frames[i]
    fil = (f.get("file") or "").split("/")[-1]
    return "{} ({}:{})".format(f.get("name", "?"), fil, f.get("line"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", type=Path)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--thread", default=None, help="substring of the thread name to keep")
    ap.add_argument("--min-pct", type=float, default=1.0, help="floor for the total-time table")
    a = ap.parse_args()
    d = json.loads(a.profile.read_text())
    frames = d["shared"]["frames"]

    for prof in d["profiles"]:
        tname = prof.get("name", "?")
        if a.thread and a.thread not in tname:
            continue
        if prof.get("type") != "sampled":
            print("=== thread {}: unsupported profile type {}".format(tname, prof.get("type")))
            continue
        self_w, total_w = collections.Counter(), collections.Counter()
        total = 0.0
        for stack, w in zip(prof["samples"], prof["weights"]):
            total += w
            if not stack:
                continue
            self_w[stack[-1]] += w
            for fr in set(stack):
                total_w[fr] += w
        if total <= 0:
            continue
        print("=== thread {}  {:.2f} s sampled".format(tname, total))
        print("  -- self time")
        for fr, w in self_w.most_common(a.top):
            print("  {:6.2f}%  {:8.2f}s  {}".format(100.0 * w / total, w, label(frames, fr)))
        print("  -- total time (frame anywhere on the stack)")
        rows = [(w, fr) for fr, w in total_w.items() if 100.0 * w / total >= a.min_pct]
        for w, fr in sorted(rows, reverse=True)[: a.top]:
            print("  {:6.2f}%  {:8.2f}s  {}".format(100.0 * w / total, w, label(frames, fr)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
