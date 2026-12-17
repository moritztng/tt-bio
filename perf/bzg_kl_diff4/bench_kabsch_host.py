#!/usr/bin/env python3
"""CPU only: what does the B=8 sampler's rigid alignment cost on the host, and on how many threads?

`AtomDiffusion.sample` runs `weighted_rigid_align` under `serial_host()` only when rows == 1; at the B=8 serving
width it runs on the process's torch threads, while the augmentation beside it runs on one. The profile
(out/hostglue_c6.json) charges ~0.25 ms to each [8,4128,3]x[8,3,3] bmm. This times the alignment and the bmm at
the served shapes on 1 and on N threads, interleaved, and checks that the outputs are bit-identical across
thread counts (a lever that only changes the thread count must not move a digest).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import os
    import torch
    from tt_bio.boltz2 import weighted_rigid_align
    torch.set_grad_enabled(False)
    g = torch.Generator().manual_seed(0)
    B, N = 8, 4128
    x = torch.randn(B, N, 3, generator=g) * 10
    y = x + torch.randn(B, N, 3, generator=g)
    m = torch.ones(B, N)
    m[:, 4100:] = 0
    w = (m * m).unsqueeze(-1)
    pw = (w, w.sum(dim=-2, keepdim=True))
    R = torch.linalg.qr(torch.randn(B, 3, 3, generator=g))[0]

    def align():
        return weighted_rigid_align(x, y, m, m, precomputed_w=pw)

    def bmm():
        return torch.bmm(x, R)

    res, ref = {}, {}
    for nm, fn in (("align", align), ("bmm", bmm)):
        outs = {}
        for th in (1, a.threads):
            torch.set_num_threads(th)
            outs[th] = fn()
        ref[nm] = bool(torch.equal(outs[1], outs[a.threads]))
        legs = {1: [], a.threads: []}
        for rnd in range(a.rounds):
            for th in ((1, a.threads) if rnd % 2 == 0 else (a.threads, 1)):
                torch.set_num_threads(th)
                fn()
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    fn()
                legs[th].append(1e3 * (time.perf_counter() - t0) / a.reps)
        res[nm] = {f"t{th}": round(statistics.median(v), 4) for th, v in legs.items()}
    out = dict(threads=a.threads, reps=a.reps, loadavg=round(os.getloadavg()[0], 2), ms=res, bit_equal=ref,
               torch=torch.__version__, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
