#!/usr/bin/env python3
"""Which stage of RFD4's `pair_build` program bounds it: the reader's gather, the compute's unpacks, its SFPU
passes, or the DRAM traffic.

    TT_VISIBLE_DEVICES=<chip> PYTHONPATH=<tree> python perf/rfd4/e2e/pair_build_stages.py --n 352 --batch 4 \\
        --out <dir>/stages.json [--kernels <another tree>/tt_bio/kernels/pair_build --only full]

The three kernels pipeline, so the program runs at its slowest stage and a stage's cost only shows when the
others are cut below it. Each variant is the shipped kernel source with lines removed (its output is wrong and
is never read): `copy` packs the constant alone, `unpack5` keeps the five unpacks and drops the four SFPU
passes, `nogather` leaves the gathered and scale tiles unwritten, `ghalf` gathers half the rows. `floor` is nogather +
copy: one read and one write of z. `plain` is the shipped reader without `volatile` (same output). `--kernels` times another tree's kernels in the same
process and `z_sha` is the hash of `full`'s output, so two trees are paired on speed and on bits. Synced around `reps` launches, AICLK sampled during the cell.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import ttnn  # noqa: E402

import clocksample  # noqa: E402

SFPU = ("_binary_tile_init();", "_binary_tile(0, 1, 0);")
GATHER = ("d[c] = v;", "face_row(r, 0) * 4);", "face_row(r, 1) * 4);")


def compute_src(src: str, mode: str) -> str:
    lines, out, skip = src.splitlines(), [], False
    for ln in lines:
        if mode == "copy":
            if "copy_tile_to_dst_init_short(cb_g);" in ln:
                skip = True
            if "tile_regs_commit();" in ln:
                skip = False
        if skip or (mode == "unpack5" and any(k in ln for k in SFPU)):
            continue
        out.append(ln)
    assert len(out) < len(lines), mode
    return "\n".join(out) + "\n"


def reader_src(src: str, mode: str) -> str:
    if mode == "plain":   # the same reader through plain pointers: the output is the shipped one
        assert "volatile " in src
        return src.replace("volatile ", "")
    if mode == "ghalf":   # the gather writes rows 0..15 only: what the reader costs with half the gather elsewhere
        head = "for (uint32_t r = 0; r < 32; ++r) {"
        assert src.count(head) == 2
        i = src.rindex(head)
        return src[:i] + head.replace("r < 32", "r < 16") + src[i + len(head):]
    out = [ln for ln in src.splitlines() if not any(k in ln for k in GATHER)]
    assert len(out) == len(src.splitlines()) - 3
    return "\n".join(out) + "\n"


VARIANTS = {"full": (None, None), "unpack5": ("unpack5", None), "copy": ("copy", None),
            "plain": (None, "plain"), "ghalf": (None, "ghalf"), "nogather": (None, "nogather"),
            "floor": ("copy", "nogather")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=352)
    ap.add_argument("--c", type=int, default=384)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--kernels", type=Path, help="kernel directory to time instead of this tree's")
    ap.add_argument("--only", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    a = ap.parse_args()

    from tt_bio import pair_build as PB
    from tt_bio import tenstorrent as T

    dev = T.get_device(trace=None)
    b, n, c, nb = a.batch, a.n, a.c, 22
    g = torch.Generator().manual_seed(0)
    rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    tl = dict(layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.float32)
    const = ttnn.from_torch(torch.randn(1, n, n, c, generator=g), **tl)
    table = ttnn.from_torch(torch.randn(nb, c, generator=g), dtype=ttnn.float32, **rm)
    bins = ttnn.from_torch(torch.randint(0, nb, (b * n, n), generator=g).to(torch.int32), dtype=ttnn.uint32, **rm)
    scale = ttnn.from_torch(torch.rand(b * n, n, generator=g), dtype=ttnn.float32, **rm)
    wg, beta = (ttnn.from_torch(torch.randn(b, 1, c, generator=g).expand(b, 32, c).contiguous(), **tl) for _ in range(2))
    shipped = a.kernels or PB.KERNEL_DIR
    res, sha = {}, None
    with clocksample.during(period=1.0) as clk:
        for name in a.only:
            cmode, rmode = VARIANTS[name]
            with tempfile.TemporaryDirectory() as tmp:
                for f in ("reader.cpp", "writer.cpp", "compute.cpp"):
                    s = (shipped / f).read_text()
                    if f == "compute.cpp" and cmode:
                        s = compute_src(s, cmode)
                    if f == "reader.cpp" and rmode:
                        s = reader_src(s, rmode)
                    (Path(tmp) / f).write_text(s)
                PB.KERNEL_DIR = Path(tmp)
                PB._CACHE.clear()
                z = PB.pair_build(const, table, bins, scale, wg, beta)   # compiles
                if name == "full":
                    sha = hashlib.sha256(ttnn.to_torch(z).contiguous().numpy().tobytes()).hexdigest()
                ttnn.deallocate(z)
                ms = []
                for _ in range(3):
                    ttnn.synchronize_device(dev)
                    t = time.perf_counter()
                    for _ in range(a.reps):
                        ttnn.deallocate(PB.pair_build(const, table, bins, scale, wg, beta))
                    ttnn.synchronize_device(dev)
                    ms.append(1e3 * (time.perf_counter() - t) / a.reps)
                res[name] = {"ms": round(statistics.median(ms), 3), "runs": [round(x, 3) for x in ms]}
                print(name, res[name], flush=True)
    PB._CACHE.clear()
    summ = clk.summary()
    tiles = b * n * (n // 32) * (c // 32)
    out = {"n": n, "c": c, "batch": b, "reps": a.reps, "tiles": tiles, "variants": res, "z_sha": sha,
           "kernels": str(shipped),
           "us_a_tile_core": {k: round(v["ms"] * 1e3 * 64 / tiles, 2) for k, v in res.items()},
           "aiclk": summ, "load1": round(os.getloadavg()[0], 2), "nproc": os.cpu_count(),
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
