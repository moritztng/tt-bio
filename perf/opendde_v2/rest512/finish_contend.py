"""Card-free model of the finisher under the next fold's trunk dispatch.

The overlapped finish runs `protenix_output.summarize` on a worker thread while the main thread dispatches the
next trunk: a stream of short C calls that keep the GIL. Every torch op in `summarize` drops the GIL and has to
win it back, which costs one switch interval plus the rest of the main thread's current call. This runs
`summarize` at the 512 cell's shape (5 samples, 4 chains) alone and then beside a main thread that holds the GIL
in calls of `--hold-ms`, at each `--interval-ms`, and prints the finisher's seconds and what the main thread lost.

    python finish_contend.py [--n 512] [--chains 4] [--hold-ms 0.3 3] [--interval-ms 5 0.1]
Random logits: timing only.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tt_bio.protenix_output import summarize  # noqa: E402


def inputs(n, chains, samples):
    g = torch.Generator().manual_seed(0)
    na = int(n * 7.8)
    asym = torch.arange(n) * chains // n
    a2t = torch.arange(na) * n // na
    r = lambda *s: torch.randn(*s, generator=g)
    return (r(samples, n, n, 64), r(samples, na, 50), r(samples, n, n, 64), torch.rand(n, n, generator=g), asym,
            torch.ones(n, dtype=torch.long), r(samples, na, 3) * 30, a2t, torch.ones(na, dtype=torch.long), 10)


def hold(ms):
    """A C call that keeps the GIL for about `ms`, and its measured length."""
    k = 1000
    while True:
        t = time.perf_counter()
        sum(range(k))
        dt = time.perf_counter() - t
        if dt * 1e3 >= ms * 0.9:
            return k, dt * 1e3
        k = int(k * max(1.3, ms / max(dt * 1e3, 1e-3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--hold-ms", type=float, nargs="+", default=[0.3, 3.0])
    ap.add_argument("--interval-ms", type=float, nargs="+", default=[5.0, 0.1])
    a = ap.parse_args()
    args = inputs(a.n, a.chains, a.samples)
    summarize(*args)
    t = time.perf_counter()
    summarize(*args)
    alone = time.perf_counter() - t
    print(f"summarize alone {alone:.3f} s  n {a.n} chains {a.chains} samples {a.samples} "
          f"torch threads {torch.get_num_threads()}", flush=True)
    for ms in a.hold_ms:
        k, real = hold(ms)
        t = time.perf_counter()
        for _ in range(200):
            sum(range(k))
        free = (time.perf_counter() - t) / 200
        for iv in a.interval_ms:
            sys.setswitchinterval(iv / 1e3)
            done = {}
            th = threading.Thread(target=lambda: (summarize(*args), done.setdefault("t", time.perf_counter())))
            t0 = time.perf_counter()
            th.start()
            calls = 0
            while "t" not in done:
                sum(range(k))
                calls += 1
            th.join()
            fin = done["t"] - t0
            lost = fin - calls * free
            print(f"hold {real:.2f} ms interval {iv} ms: finisher {fin:.2f} s ({fin / alone:.1f}x), "
                  f"main thread lost {lost:.2f} s of {fin:.2f}", flush=True)
    sys.setswitchinterval(0.005)


if __name__ == "__main__":
    main()
