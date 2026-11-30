"""Blackhole matmul roof by operand format and fidelity, at square sizes and at RFD4's pair shapes.

    TT_VISIBLE_DEVICES=<chip> timeout <s> python perf/rfn/bh_roof/roof.py --weights <bundle> --out <dir> \
        [--sections square,contract,linear] [--n 512 256 128] [--square 8192 4096 2048] [--deadline <epoch>]

Three sections, every cell = operand formats (bf16 or bfloat8_b on each side, bf16 or bfloat8_b out) x fidelity
(HiFi4 / HiFi2 / LoFi) x accumulate config (`roof`: bf16 dest, no packer accumulate, the square-8192 roof method of
scripts/profiling/roofline_bh.py; `trunk`: fp32 dest + packer L1 accumulate, what RFD4's trunk runs):

* square     ttnn.matmul [N, N] x [N, N], DRAM, ttnn's own plan. The roof CEILING.md quotes is the bf16 row at 8192.
* contract   the triangle contraction ttnn.matmul([c, n, n], [c, n, n], transpose_b), c = 256 from the checkpoint,
             a = p * sigmoid(g) of layer-normed rows through layer 0's in-projection.
* linear     [n^2, K] x [K, N] at the pair block's four products (trimul in-projection 384 -> 1024 and its
             transpose back, pair transition 384 -> 768 and 768 -> 384), no bias and no activation, through
             ttnn.linear and through experimental.minimal_matmul at the best block of pair_mm's family.

A cell is timed two ways after 3 warm calls: `ms` = the mean of `--iters` back-to-back calls closed by one
synchronize_device (the roof method), `ms_call` = the median of `--reps` calls each synced on its own. TFLOP/s is
2 M K N / ms. `err` is the relative RMS of a row sample against the float64 product of the same operands as bf16
values, so a block-float operand's rounding counts as error. AICLK is sampled on a thread through the run and each
cell carries the min it saw (plus one direct read at its end); under 1200 MHz the cell is an artifact.

Cells append to <dir>/cells.jsonl and a rerun skips the ones already there, so a window that ends mid-grid loses
nothing. A cell that began and never finished (a hang, a kill) is skipped on the rerun and listed as `unfinished`.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "perf"))

import torch

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402

FIDS = ("HiFi4", "HiFi2", "LoFi")
ACCS = {"roof": (False, False), "trunk": (True, True)}          # fp32_dest_acc_en, packer_l1_acc
FORMATS = (("bf16", "bf16", "bf16"), ("bf16", "bfp8", "bf16"), ("bfp8", "bf16", "bf16"), ("bfp8", "bfp8", "bf16"),
           ("bf16", "bfp8", "bfp8"), ("bfp8", "bfp8", "bfp8"))  # in0, in1, out
ROWS = 16384


def mm_blocks(kt, nt, rows_t):
    """pair_mm's swept block family (perf/rfd4/bfp8/mm_sweep.py). A wider grid hung a card on 10-22."""
    for M in (4, 8):
        for Kb in sorted({min(kt, 8), min(kt, 4), min(kt, 6)}):
            for Nb, sh, sw in ((1, 4, 1), (2, 2, 2), (4, 1, 4)):
                if kt % Kb == 0 and nt % Nb == 0 and rows_t % M == 0:
                    yield M, Kb, Nb, sh, sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="square,contract,linear")
    ap.add_argument("--n", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--square", type=int, nargs="+", default=[8192, 4096, 2048])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--deadline", type=float, default=0, help="unix time to stop starting new cells at")
    a = ap.parse_args()

    import ttnn
    from safetensors import safe_open

    from tt_bio.tenstorrent import COMPUTE_GRID_MAIN, _mm_core_coord, get_device

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "cells.jsonl"
    done, began = set(), set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            (began if r.get("ev") == "begin" else done).add(r["id"])

    def emit(r):
        with log.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    for i in sorted(began - done):
        emit(dict(id=i, unfinished=True))
        done.add(i)

    dev = get_device()
    grid = dev.compute_with_storage_grid_size()
    mm_grid = _mm_core_coord(*COMPUTE_GRID_MAIN)
    DT = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}

    def ckc(fid, acc):
        f32, pk = ACCS[acc]
        return ttnn.types.BlackholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                       math_approx_mode=True, fp32_dest_acc_en=f32, packer_l1_acc=pk)

    def up(t, d):
        return ttnn.from_torch(t.float().contiguous(), dtype=DT[d], layout=ttnn.TILE_LAYOUT, device=dev,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    clk = clocksample.during(period=0.25)

    def clock_now():
        r = clocksample._sysfs_reading()
        return r and r[0][0]

    def time_fn(fn):
        """(ms back-to-back with one closing sync, ms median of singly synced calls)."""
        for _ in range(3):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(a.iters):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        loop = (time.perf_counter() - t0) / a.iters
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            y = fn()
            ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t0)
            ttnn.deallocate(y)
        return 1e3 * loop, 1e3 * sorted(ts)[len(ts) // 2]

    def cell(cid, meta, fn, flops, ref, sample):
        """Time `fn` and grade `sample(fn())` (a torch tensor) against `ref`. Returns ms or None."""
        if cid in done:
            return None
        if a.deadline and time.time() > a.deadline:
            raise TimeoutError
        emit(dict(id=cid, ev="begin"))
        i0 = len(clk.clocks.get(0, ()))
        row = dict(id=cid, **meta)
        try:
            row["ms"], row["ms_call"] = time_fn(fn)
            row["tflops"] = flops / row["ms"] / 1e9
            if ref is not None:
                got = sample(fn()).double()
                row["err"] = float(((got - ref).pow(2).mean() / ref.pow(2).mean()).sqrt())
                row["finite"] = bool(torch.isfinite(got).all())
        except Exception as e:  # noqa: BLE001
            row["refused"] = str(e).strip().splitlines()[0][:160]
        seen = clk.clocks.get(0, [])[i0:] + [c for c in (clock_now(),) if c]
        row["aiclk_min"], row["aiclk_max"] = (min(seen), max(seen)) if seen else (None, None)
        row["load"] = round(os.getloadavg()[0] / (os.cpu_count() or 1), 2)
        emit(row)
        done.add(cid)
        return row.get("ms")

    def read(y, *ends):
        """The leading corner of `y` as torch, cut on the card so a 1 GB output is not read back whole."""
        try:
            s = ttnn.slice(y, [0] * len(ends), list(ends))
            ttnn.deallocate(y)
            y = s
        except RuntimeError:
            pass
        t = ttnn.to_torch(y)
        ttnn.deallocate(y)
        return t[tuple(slice(0, e) for e in ends)]

    def grid_cells(prefix, meta, x, w, flops, ref, sample, call, accs=tuple(ACCS)):
        """Every format x fidelity x accumulate cell of one product. `call(xt, wt, cfg, out dtype)` runs it."""
        held = {}
        for xd, wd, od in FORMATS:
            for d, t in ((xd, x), (wd, w)):
                if (id(t), d) not in held:
                    held[id(t), d] = up(t, d)
            xt, wt = held[id(x), xd], held[id(w), wd]
            for fid in FIDS:
                for acc in accs:
                    c = ckc(fid, acc)
                    cell(f"{prefix}|{xd}x{wd}>{od}|{fid}|{acc}", dict(meta, in0=xd, in1=wd, out=od, fid=fid, acc=acc),
                         lambda: call(xt, wt, c, DT[od]), flops, ref, sample)
        for t in held.values():
            ttnn.deallocate(t)

    f = safe_open(str(Path(a.weights) / "model.safetensors"), "pt")
    g = lambda k: f.get_tensor("nn.pair_update_layers.0." + k).double()  # noqa: E731
    w_in = torch.cat([g("tri_mult_out." + s) for s in ("linear_a_p.weight", "linear_b_p.weight",
                                                         "linear_a_g.weight", "linear_b_g.weight")])   # [1024, 384]
    w_fc1, w_fc2 = g("transition_out.linear_1.weight"), g("transition_out.linear_2.weight")
    bf = lambda t: t.to(torch.bfloat16).double()  # noqa: E731
    rows = lambda n: torch.nn.functional.layer_norm(  # noqa: E731
        torch.randn(n * n, 384, generator=torch.Generator().manual_seed(n), dtype=torch.float64), (384,))
    sections = a.sections.split(",")
    matmul = lambda xt, wt, c, od: ttnn.matmul(xt, wt, compute_kernel_config=c, dtype=od,  # noqa: E731
                                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
    emit(dict(id=f"run|{time.time():.0f}", ev="run", grid=str(grid), mm_grid=str(mm_grid), arch=str(dev.arch()),
              argv=sys.argv[1:], sha=os.environ.get("TREE_SHA")))
    try:
        with clk:
            if "square" in sections:
                for N in a.square:
                    gen = torch.Generator().manual_seed(N)
                    x, y = (torch.randn(N, N, generator=gen).to(torch.bfloat16) for _ in range(2))
                    ref = x[:256].double() @ y.double()
                    grid_cells(f"square|{N}", dict(section="square", N=N), x, y, 2.0 * N ** 3, ref,
                               lambda o, N=N: read(o, 256, N), matmul)
            if "contract" in sections:
                for n in a.n:
                    p = rows(n) @ w_in.t()
                    ab = (p[:, :512] * torch.sigmoid(p[:, 512:])).reshape(n, n, 512).permute(2, 0, 1)
                    ta, tb = ab[:256].to(torch.bfloat16), ab[256:].to(torch.bfloat16)                      # [c, n, n]
                    ref = ta[:4].double() @ tb[:4].double().transpose(1, 2)
                    grid_cells(f"contract|{n}", dict(section="contract", n=n, c=256), ta, tb, 2.0 * 256 * n ** 3, ref,
                               lambda o, n=n: read(o, 4, n, n),
                               lambda xt, wt, c, od: ttnn.matmul(xt, wt, transpose_b=True, compute_kernel_config=c,
                                                                 dtype=od, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            if "linear" in sections:
                for n in a.n:
                    z = rows(n)
                    sites = (("tm_in", z, w_in.t()), ("tm_back", bf(z) @ bf(w_in.t()), w_in),
                             ("tr_fc1", z, w_fc1.t()), ("tr_fc2", torch.relu(bf(z) @ bf(w_fc1.t())), w_fc2.t()))
                    for name, x, w in sites:
                        x, w = x.to(torch.bfloat16), w.to(torch.bfloat16)
                        k, m = w.shape
                        ref = x[:ROWS].double() @ w.double()
                        meta, fl = dict(section="linear", n=n, site=name, k=k, m=m), 2.0 * n * n * k * m
                        sample = lambda o, m=m: read(o, ROWS, m)  # noqa: E731
                        # minimal_matmul: the block is picked per input format at HiFi2 on the trunk config
                        for xd in ("bf16", "bfp8"):
                            xt, wt, c = up(x, xd), up(w, xd), ckc("HiFi2", "trunk")
                            for blk in mm_blocks(k // 32, m // 32, n * n // 32):
                                cfg = ttnn.MinimalMatmulConfig(
                                    M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2], subblock_h=blk[3],
                                    subblock_w=blk[4], compute_with_storage_grid_size=mm_grid)
                                cell(f"sweep|{n}|{name}|{xd}|{blk}", dict(meta, path="mm_sweep", in0=xd, blk=blk),
                                     lambda: ttnn.experimental.minimal_matmul(
                                         input_tensor=xt, weight_tensor=wt, compute_kernel_config=c,
                                         dtype=ttnn.bfloat16, config=cfg), fl, None, None)
                            ttnn.deallocate(xt), ttnn.deallocate(wt)
                        best = {}   # read back from the log, so a rerun picks the same block
                        for line in log.read_text().splitlines():
                            r = json.loads(line)
                            if r.get("path") == "mm_sweep" and (r["n"], r["site"]) == (n, name) and "ms" in r:
                                if r["ms"] < best.get(r["in0"], (1e9,))[0]:
                                    best[r["in0"]] = (r["ms"], tuple(r["blk"]))

                        def mm(xt, wt, c, od):
                            blk = best[("bfp8" if xt.dtype == ttnn.bfloat8_b else "bf16")][1]
                            return ttnn.experimental.minimal_matmul(
                                input_tensor=xt, weight_tensor=wt, compute_kernel_config=c, dtype=od,
                                config=ttnn.MinimalMatmulConfig(
                                    M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2], subblock_h=blk[3],
                                    subblock_w=blk[4], compute_with_storage_grid_size=mm_grid))

                        if len(best) == 2:
                            grid_cells(f"mm|{n}|{name}", dict(meta, path="minimal_matmul", blocks={k_: v[1] for k_, v in best.items()}), x, w, fl,
                                       ref, sample, mm)
                        grid_cells(f"lin|{n}|{name}", dict(meta, path="linear"), x, w, fl, ref, sample,
                                   lambda xt, wt, c, od: ttnn.linear(xt, wt, compute_kernel_config=c, dtype=od,
                                                                     memory_config=ttnn.DRAM_MEMORY_CONFIG))
            emit(dict(id=f"end|{time.time():.0f}", ev="end", aiclk=clk.summary().get(0)))
    except TimeoutError:
        emit(dict(id=f"end|{time.time():.0f}", ev="deadline", aiclk=clk.summary().get(0)))
    print(clk.line())


if __name__ == "__main__":
    main()
