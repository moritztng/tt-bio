#!/usr/bin/env python3
"""Does `pair_swiglu_hsplit`'s cost follow the hsplit GROUP SIZE, at fixed x/z traffic?

Reads the jsonl of `attr.py --chunks P` legs (`hsplit_P_c<chip>_cz<cz>_ns<ns>/attr.P*.jsonl`) and
prints, per leg, the kernel split off the MINIMUM over reps: the data pass (`skel`), the matmuls,
the silu, and the remainder the named work does not explain.

P is the number of equal hidden chunks and therefore the number of cores a row tile is relayed
through, so P moves the relay cost and leaves the bytes alone. A stall that is per-row-tile
semaphore cost grows with P; one that is bandwidth does not.

Chip is parsed from `_c<N>_cz`, not from a `rsplit("_c")`: `hsplit_ns_stall.py` takes the LAST
`_c` in the directory name, which in `..._c4_cz320_ns512` is the one in `cz320`.
"""
import argparse
import glob
import json
import os
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="attr jsonl files or directories holding them")
    a = ap.parse_args()
    files = []
    for p in a.paths:
        files += sorted(glob.glob(os.path.join(p, "attr.*.jsonl"))) if os.path.isdir(p) else [p]

    print(f"{'chip':>5} {'c_z':>5} {'ns':>5} {'P':>3} {'hsplit':>8} {'skel':>8} {'matmul':>8} "
          f"{'silu':>7} {'stall':>8} {'stall%':>7} {'ship':>8} {'forced':>8} {'clk':>5} {'spread':>7}")
    for path in files:
        d_ = os.path.basename(os.path.dirname(path))
        m = re.match(r"\w*?_c(\d+)_cz(\d+)_ns(\d+)", d_)
        if not m:
            raise SystemExit(f"{path}: directory name does not carry _c<chip>_cz<c_z>_ns<n>")
        chip, cz, ns = m.groups()
        pm = re.search(r"attr\.P(\d+)\.jsonl", path)
        P = pm.group(1) if pm else "-"
        for line in open(path):
            d = json.loads(line)
            if not d.get("eligible", True):
                print(f"{chip:>5} {cz:>5} {d['n']:>5} {P:>3}  NOT ELIGIBLE  ship_tiles={d.get('ship_tiles')}")
                continue
            ms = d.get("ms_all") or {}
            if not ms:
                raise SystemExit(f"{path} n={d['n']}: no ms_all, nothing to minimise over")
            lo = {k: min(v) for k, v in ms.items()}
            need = ("hsplit", "skel", "no_mm", "no_silu")
            if any(k not in lo for k in need):
                raise SystemExit(f"{path} n={d['n']}: missing arms {set(need) - set(lo)}")
            h, skel = lo["hsplit"], lo["skel"]
            mm, silu = h - lo["no_mm"], h - lo["no_silu"]
            stall = h - (skel + mm + silu)
            # CLOCK DISCIPLINE: the LEASED chip's AICLK. Most of a Galaxy idles at 800 MHz, so a
            # median over every node reports 800 for a leg whose own chip never left 1350.
            node = (d.get("aiclk") or {}).get(f"tenstorrent!{chip}")
            if node is None:
                raise SystemExit(f"{path}: no aiclk for the leased chip tenstorrent!{chip}")
            print(f"{chip:>5} {cz:>5} {d['n']:>5} {P:>3} {h:8.3f} {skel:8.3f} {mm:8.3f} {silu:7.3f} "
                  f"{stall:8.3f} {100 * stall / h:6.1f}% {lo.get('ws_ship', float('nan')):8.3f} "
                  f"{lo.get('ws_forced', float('nan')):8.3f} {node.get('med', 0):>5} "
                  f"{max(ms['hsplit']) / min(ms['hsplit']):6.2f}x")


if __name__ == "__main__":
    main()
