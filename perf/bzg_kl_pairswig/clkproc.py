#!/usr/bin/env python3
"""Out-of-process AICLK + board-power sampler, and the window join that reads it back.

`perf/clocksample.py` samples on a Python thread. That works for a fold census, where the main
thread sits in `synchronize_device` with the GIL released for seconds at a time. It does NOT work
for a microbenchmark: 1500 back-to-back ttnn dispatches keep the GIL busy and the sampler thread
gets one reading for the whole window, so every row comes back `n=1` and the clock normalization
rests on a single sample. A number carried by one clock sample is not a clocked number.

So sample from a separate process, like `perf/bzg_power/powersample.py` does, and join by wall
window afterwards. Same sysfs source as clocksample (`tt_aiclk`, hwmon `power1_input`), same
units, so the numbers stay comparable with every other BZG harness.

Standalone:  python3 clkproc.py --out samples.tsv --period 0.05
In a harness: `with Sampler(path) as s: ... ; s.window(t0, t1)`.
"""
from __future__ import annotations

import argparse
import glob
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _nodes():
    """sysfs class dirs for the visible chips, in TT_VISIBLE_DEVICES order."""
    from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
    m = umd_index_to_dev_node()
    vis = os.environ.get("TT_VISIBLE_DEVICES", "")
    idx = visible_device_indices(vis) if vis.strip() else sorted(m)
    return [f"/sys/class/tenstorrent/tenstorrent!{m.get(k)}" for k in idx]


def run(out, period):
    dirs = _nodes()
    pw = [next(iter(glob.glob(f"{d}/device/hwmon/hwmon*/power1_input")), None) for d in dirs]
    with open(out, "w", buffering=1) as f:
        while True:
            t = time.time()
            for i, d in enumerate(dirs):
                try:
                    with open(f"{d}/tt_aiclk") as h:
                        clk = int(h.read())
                except (OSError, ValueError):
                    continue
                w = ""
                if pw[i]:
                    try:
                        with open(pw[i]) as h:
                            w = f"{int(h.read()) / 1e6:.1f}"
                    except (OSError, ValueError):
                        w = ""
                f.write(f"{t:.3f}\t{i}\t{clk}\t{w}\n")
            time.sleep(period)


class Sampler:
    """Runs `clkproc.py` as a child for the life of the block; `window(t0, t1)` summarises a slice."""

    def __init__(self, path, period=0.05, dev=0):
        self.path, self.period, self.dev = str(path), period, dev

    def __enter__(self):
        self._p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                    "--out", self.path, "--period", str(self.period)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.4)
        return self

    def __exit__(self, *exc):
        self._p.terminate()
        try:
            self._p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._p.kill()
        return False

    def window(self, t0, t1):
        """{aiclk_med/min/max/n, w_mean/w_max/w_n} over samples taken inside [t0, t1] on `dev`."""
        clk, pw = [], []
        try:
            for line in Path(self.path).read_text().splitlines():
                p = line.split("\t")
                if len(p) < 3:
                    continue
                t = float(p[0])
                if int(p[1]) != self.dev or not (t0 <= t <= t1):
                    continue
                clk.append(int(p[2]))
                if len(p) > 3 and p[3]:
                    pw.append(float(p[3]))
        except OSError:
            pass
        if not clk:
            return {"aiclk_med": None, "aiclk_n": 0}
        s = sorted(clk)
        out = {"aiclk_med": s[len(s) // 2], "aiclk_min": s[0], "aiclk_max": s[-1], "aiclk_n": len(s),
               "aiclk_p10": s[max(0, int(0.1 * len(s)) - 1)]}
        if pw:
            out.update(w_mean=round(statistics.mean(pw), 1), w_max=round(max(pw), 1), w_n=len(pw))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--period", type=float, default=0.05)
    a = ap.parse_args()
    run(a.out, a.period)
