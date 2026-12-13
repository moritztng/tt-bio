"""The trimul's 512 x 512 pair linears at 1024 tokens (p_out and g_out, 2 x 34 s a WH fold at 0.24 of roof):
tt-bio's shipped `_pair_proj_linear` against `minimal_matmul` block configs, timed and graded against float64.

    TT_VISIBLE_DEVICES=<chip> python perf/opendde_v2/pp512_sweep.py --out <json> [--n 1024] [--reps 10]

`shipped` is `_pair_proj_linear` with this width kept out of the minimal_matmul gate (K tiles 16 joined it in
1d0ca68f1), `gated` the same call with it admitted.
Fidelity arms HiFi4 and HiFi2, fp32 accumulate both. Error is rel RMS on a row sample against float64;
`equal` says whether the config is torch.equal to the shipped call at the same fidelity.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402

ROWS = 4096


def blocks(kt, nt, rows_t):
    """pair_mm's block family (perf/rfd4/bfp8/mm_sweep.py); wider grids hung a card in minimal_matmul."""
    for M in (4, 8):
        for Kb in sorted({min(kt, 8), min(kt, 4)}):
            for Nb, sh, sw in ((1, 4, 1), (2, 2, 2), (4, 1, 4)):
                if kt % Kb or nt % Nb or rows_t % M:
                    continue
                yield M, Kb, Nb, sh, sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--c", type=int, default=512)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--blocks", default="", help="';'-separated M,K,N,sh,sw blocks to time instead of the family")
    ap.add_argument("--fids", default="HiFi4,HiFi2")
    a = ap.parse_args()

    import ttnn

    from tt_bio import tenstorrent as T

    dev = T.get_device()
    grid = T._mm_core_coord(*T.COMPUTE_GRID_MAIN)
    g = torch.Generator().manual_seed(0)
    n, c = a.n, a.c
    x = torch.randn(1, n, n, c, generator=g)          # a layer-normed pair: unit scale
    w = torch.randn(c, c, generator=g) / c ** 0.5     # [in, out], as tt-bio uploads it
    ref = x.reshape(-1, c)[:ROWS].double() @ w.double()
    xt = ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    wt = ttnn.from_torch(w.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    del x

    def timed(fn, reps):
        ts = []
        for _ in range(reps + 2):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            y = fn()
            ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t0)
            ttnn.deallocate(y)
        ts = sorted(ts[2:])
        return 1e3 * ts[len(ts) // 2]

    def rows_of(y):
        got = ttnn.to_torch(y).reshape(-1, c)[:ROWS]
        ttnn.deallocate(y)
        return got

    def err(got):
        d = got.double()
        return float(((d - ref).pow(2).mean() / ref.pow(2).mean()).sqrt())

    res = []
    with clocksample.during() as clk:
        for fid in a.fids.split(","):
            ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                   math_approx_mode=False, fp32_dest_acc_en=True,
                                                   packer_l1_acc=True)
            # "shipped" is the DRAM linear the width took before kt 16 joined the minimal_matmul gate.
            kt0 = T._PAIR_PROJ_MM_KT
            T._PAIR_PROJ_MM_KT = kt0 - {c // 32}
            try:
                ship = lambda: T._pair_proj_linear(xt, wt, ckc, ttnn.bfloat16)  # noqa: E731
                row = dict(n=n, c=c, fid=fid, shipped_ms=timed(ship, a.reps))
                base = rows_of(ship())
            finally:
                T._PAIR_PROJ_MM_KT = kt0
            row["shipped_err"] = err(base)
            row["configs"] = []
            # The shipping route: `_pair_proj_linear` with this K width admitted to the minimal_matmul gate.
            T._PAIR_PROJ_MM_KT = kt0 | {c // 32}
            try:
                gate = lambda: T._pair_proj_linear(xt, wt, ckc, ttnn.bfloat16)  # noqa: E731
                row["gated_ms"] = timed(gate, a.reps)
                got = rows_of(gate())
                row["gated_err"], row["gated_equal"] = err(got), bool(torch.equal(got, base))
                print(fid, "gated", round(row["gated_ms"], 2), flush=True)
            finally:
                T._PAIR_PROJ_MM_KT = kt0
            fam = ([tuple(int(v) for v in b.split(",")) for b in a.blocks.split(";")] if a.blocks
                   else blocks(c // 32, c // 32, n * n // 32))
            for blk in fam:
                cfg = ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2],
                                               subblock_h=blk[3], subblock_w=blk[4],
                                               compute_with_storage_grid_size=grid)
                mm = lambda: ttnn.experimental.minimal_matmul(  # noqa: E731
                    input_tensor=xt, weight_tensor=wt, bias_tensor=None, compute_kernel_config=ckc,
                    dtype=ttnn.bfloat16, config=cfg)
                print("try", fid, blk, flush=True)   # a hang names its config
                try:
                    ms = timed(mm, a.reps)
                except RuntimeError as e:
                    row["configs"].append(dict(blk=blk, refused=str(e).splitlines()[0][:120]))
                    continue
                got = rows_of(mm())
                row["configs"].append(dict(blk=blk, ms=ms, err=err(got), equal=bool(torch.equal(got, base))))
                print(fid, blk, round(ms, 2), "ms vs shipped", round(row["shipped_ms"], 2), flush=True)
            res.append(row)
    out = dict(rows=res, aiclk=clk.summary() if hasattr(clk, "summary") else str(clk))
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, default=str)[:2000])


if __name__ == "__main__":
    main()
