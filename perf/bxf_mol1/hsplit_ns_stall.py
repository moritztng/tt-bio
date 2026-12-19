#!/usr/bin/env python3
"""Does `pair_swiglu_hsplit`'s unexplained stall scale with the bytes or stay flat?

Reads attr.py --attr jsonl lines and, per n, prints the named work (data pass, matmuls, silu)
against the measured call, and the remainder. Uses the MINIMUM over reps, not attr.py's median:
on a shared Galaxy host the median carries other rows' contention (reps run 2-10x long), while
the minimum is the least-disturbed reading of the same kernel. Spread is printed so a run whose
minimum is itself polluted is visible rather than silently believed.

Flat remainder across n = pipeline fill / CB handshakes (a fixed cost per call).
Remainder scaling with n^2 = contention for the same bandwidth the data pass already uses,
which is a much weaker case for an overlap rewrite.
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    a = ap.parse_args()

    print(f"{'file':14} {'n':>5} {'hsplit':>8} {'skel':>8} {'matmul':>8} {'silu':>8} "
          f"{'named':>8} {'stall':>8} {'stall%':>7} {'clk':>5} {'spread':>7}")  # clk = the leased chip
    for path in a.jsonl:
        tag = path.split("/")[-2][-3:]
        for line in open(path):
            d = json.loads(line)
            ms = d.get("ms_all") or {}
            if not ms:
                raise SystemExit(f"{path}: no ms_all, nothing to minimise over")
            lo = {k: min(v) for k, v in ms.items()}
            need = ("hsplit", "skel", "no_mm", "no_silu")
            if any(k not in lo for k in need):
                raise SystemExit(f"{path} n={d['n']}: missing arms {set(need) - set(lo)}")
            h, skel = lo["hsplit"], lo["skel"]
            mm, silu = h - lo["no_mm"], h - lo["no_silu"]
            named = skel + mm + silu
            stall = h - named
            reps = ms["hsplit"]
            spread = max(reps) / min(reps)
            # CLOCK DISCIPLINE: the LEASED chip's AICLK, never a median over the box. Most of a
            # Galaxy idles at 800 MHz, so the all-node median reports 800 for a leg that ran at 1350.
            chip = path.split("/")[-2].rsplit("_c", 1)[-1]
            node = d.get("aiclk", {}).get(f"tenstorrent!{chip}")
            if node is None:
                raise SystemExit(f"{path}: no aiclk for the leased chip tenstorrent!{chip}")
            clkmed = node.get("med", 0)
            print(f"{tag:14} {d['n']:>5} {h:8.3f} {skel:8.3f} {mm:8.3f} {silu:8.3f} "
                  f"{named:8.3f} {stall:8.3f} {100 * stall / h:6.1f}% {clkmed:>5} {spread:6.1f}x")


if __name__ == "__main__":
    main()
