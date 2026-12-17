#!/usr/bin/env python3
"""20 Hz read-only sysfs sampler of Blackhole board telemetry, one line per chip per tick.

    python powersample.py --nodes 0,2 --hz 20 --out power.tsv [--stop-file F]

Columns: unix_t node aiclk_mhz power_w current_a temp_c vcore_mv. The node is the
/dev/tenstorrent/N index (UMD index -> node via tt_bio.runtime.umd_index_to_dev_node).
Reads only; never writes a limit. Exits on SIGTERM/SIGINT or when --stop-file appears.
"""
import argparse
import glob
import os
import signal
import sys
import time


def _paths(n):
    d = f"/sys/class/tenstorrent/tenstorrent!{n}"
    h = glob.glob(f"{d}/device/hwmon/hwmon*")[0]
    return [f"{d}/tt_aiclk", f"{h}/power1_input", f"{h}/curr1_input", f"{h}/temp1_input", f"{h}/in0_input"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", required=True)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--max-s", type=float, default=7200.0)
    a = ap.parse_args()
    nodes = [int(x) for x in a.nodes.split(",")]
    paths = {n: _paths(n) for n in nodes}
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    period = 1.0 / a.hz
    t_end = time.time() + a.max_s
    with open(a.out, "w", buffering=1 << 16) as f:
        f.write("t\tnode\taiclk\tP_W\tI_A\tT_C\tV_mV\n")
        nxt = time.monotonic()
        k = 0
        while not stop and time.time() < t_end:
            t = time.time()
            for n in nodes:
                v = []
                for p in paths[n]:
                    try:
                        with open(p) as g:
                            v.append(int(g.read()))
                    except (OSError, ValueError):
                        v.append(-1)
                f.write(f"{t:.3f}\t{n}\t{v[0]}\t{v[1]/1e6:.1f}\t{v[2]/1e3:.1f}\t{v[3]/1e3:.1f}\t{v[4]}\n")
            k += 1
            if a.stop_file and k % 20 == 0 and os.path.exists(a.stop_file):
                break
            nxt += period
            dt = nxt - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            else:
                nxt = time.monotonic()
    return 0


if __name__ == "__main__":
    sys.exit(main())
