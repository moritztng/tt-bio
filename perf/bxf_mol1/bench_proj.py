"""What rate can Mol-1's pair projection actually reach on Blackhole?

The sub-op profile puts 70 % of every trunk op in LayerNorm + projection passes over the pair tensor and
only 15 % in the triangle matmul; `bench_bw.py` then showed the part copies that tensor at 399 GB/s while
a stock `ttnn.linear` z -> 2H runs at 68.9 GB/s. This sweeps the projection shape over the knobs that
decide a tall-skinny matmul's rate (core grid, M-chunking, sharded in/out, program config, operand dtype)
to find what the shape can reach, so Wave-4 kernel work is costed against a measured ceiling rather than
an assumed one.

Shape: x [M, K] @ w [K, N] with M = S*S (262144 at S=512), K = c_z, N = 2*hidden.
Every config is timed the same way and priced in GB/s over the bytes it must move. A config that fails
is recorded with its error and printed; nothing is swallowed.

Run pinned on one Blackhole chip (TT_VISIBLE_DEVICES / TT_BIO_LEASE_CARDS).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch

import tt_bio.tenstorrent as T  # noqa: E402
import ttnn  # noqa: E402


def timed(fn, dev, warm=2, reps=4):
    outs = []
    for _ in range(warm):
        outs.append(fn())
    for o in outs:
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    keep = []
    for _ in range(reps):
        keep.append(fn())
    ttnn.synchronize_device(dev)
    ms = (time.perf_counter() - t0) * 1000.0 / reps
    for o in keep:
        ttnn.deallocate(o)
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--s", type=int, default=512)
    ap.add_argument("--c-z", type=int, default=320)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--reps", type=int, default=4)
    a = ap.parse_args()

    dev = T.get_device()
    gx, gy = int(T.COMPUTE_GRID_MAIN[0]), int(T.COMPUTE_GRID_MAIN[1])
    cores = gx * gy
    S, K, N = a.s, a.c_z, 2 * a.hidden
    M = S * S
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
        fp32_dest_acc_en=False, packer_l1_acc=True,
    )
    print(f"grid {gx}x{gy} = {cores} cores; M={M} K={K} N={N}", flush=True)

    torch.manual_seed(0)
    w_h = torch.randn(K, N, dtype=torch.bfloat16) * 0.05
    w = ttnn.from_torch(w_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)

    rows = []

    def record(name, chunks, ms, in_bytes, out_bytes, note=""):
        moved = in_bytes + out_bytes
        gbs = moved / (ms / 1000.0) / 1e9
        rows.append({"config": name, "chunks": chunks, "ms_total": round(ms, 3),
                     "bytes": moved, "gb_s": round(gbs, 1), "note": note})
        print(f"  {name:<40} chunks={chunks:<2} {ms:8.3f} ms  {gbs:6.1f} GB/s  {note}", flush=True)

    def fail(name, chunks, e):
        msg = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        rows.append({"config": name, "chunks": chunks, "ms_total": None, "gb_s": None, "error": msg})
        print(f"  {name:<40} chunks={chunks:<2} FAILED  {msg}", flush=True)

    def bytes_for(m_rows, in_dtype_b=2, out_dtype_b=2):
        return m_rows * K * in_dtype_b, m_rows * N * out_dtype_b

    # ---- baseline: one interleaved call, as the model does it today ---------------------------
    x_h = torch.randn(1, M, K, dtype=torch.bfloat16)
    x = ttnn.from_torch(x_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
    ib, ob = bytes_for(M)
    try:
        record("stock linear (interleaved)", 1,
               timed(lambda: ttnn.linear(x, w, compute_kernel_config=ckc), dev, reps=a.reps), ib, ob)
    except Exception as e:  # noqa: BLE001
        fail("stock linear (interleaved)", 1, e)

    try:
        cg = ttnn.CoreGrid(y=gy, x=gx)
        record("linear + core_grid", 1,
               timed(lambda: ttnn.linear(x, w, compute_kernel_config=ckc, core_grid=cg), dev, reps=a.reps),
               ib, ob)
    except Exception as e:  # noqa: BLE001
        fail("linear + core_grid", 1, e)
    ttnn.deallocate(x)

    # ---- chunked, height-sharded in0 and out, 1D program config -------------------------------
    kt, nt = K // 32, N // 32
    for chunks in (2, 4, 8, 16):
        m = M // chunks
        mt = m // 32
        if mt % cores:
            note_fit = f"mt={mt} not divisible by {cores} cores"
        else:
            note_fit = ""
        per_core_M = math.ceil(mt / cores)
        in_l1 = per_core_M * kt * 32 * 32 * 2
        out_l1 = per_core_M * nt * 32 * 32 * 2
        xc_h = torch.randn(1, m, K, dtype=torch.bfloat16)
        ib, ob = bytes_for(m)

        # (a) interleaved input, sharded program config via core_grid only
        try:
            xc = ttnn.from_torch(xc_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            cg = ttnn.CoreGrid(y=gy, x=gx)
            ms = timed(lambda: ttnn.linear(xc, w, compute_kernel_config=ckc, core_grid=cg), dev, reps=a.reps)
            record("chunked interleaved + core_grid", chunks, ms * chunks, ib * chunks, ob * chunks)
            ttnn.deallocate(xc)
        except Exception as e:  # noqa: BLE001
            fail("chunked interleaved + core_grid", chunks, e)

        # (b) height-sharded in0 and out with an explicit 1D program config
        try:
            shard = ttnn.create_sharded_memory_config(
                shape=(m, K), core_grid=ttnn.CoreGrid(y=gy, x=gx),
                strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR)
            out_shard = ttnn.create_sharded_memory_config(
                shape=(m, N), core_grid=ttnn.CoreGrid(y=gy, x=gx),
                strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR)
            xc = ttnn.from_torch(xc_h.reshape(m, K), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                                 device=dev, memory_config=shard)
            sub_w = nt if nt <= 4 else 4
            sub_h = max(1, min(per_core_M, 8 // sub_w))
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(gx, gy), in0_block_w=kt,
                out_subblock_h=sub_h, out_subblock_w=sub_w,
                per_core_M=per_core_M, per_core_N=nt,
                fuse_batch=True, fused_activation=None, mcast_in0=False)
            ms = timed(lambda: ttnn.linear(xc, w, compute_kernel_config=ckc, program_config=pc,
                                           memory_config=out_shard), dev, reps=a.reps)
            record("chunked height-sharded + 1D pc", chunks, ms * chunks, ib * chunks, ob * chunks,
                   f"L1 in {in_l1/1e6:.2f}+out {out_l1/1e6:.2f} MB/core {note_fit}")
            ttnn.deallocate(xc)
        except Exception as e:  # noqa: BLE001
            fail("chunked height-sharded + 1D pc", chunks, e)

        # (c) same, bfp8 input operand (what the model may legitimately feed a projection)
        try:
            shard = ttnn.create_sharded_memory_config(
                shape=(m, K), core_grid=ttnn.CoreGrid(y=gy, x=gx),
                strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR)
            out_shard = ttnn.create_sharded_memory_config(
                shape=(m, N), core_grid=ttnn.CoreGrid(y=gy, x=gx),
                strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR)
            xc = ttnn.from_torch(xc_h.reshape(m, K), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b,
                                 device=dev, memory_config=shard)
            sub_w = nt if nt <= 4 else 4
            sub_h = max(1, min(per_core_M, 8 // sub_w))
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(gx, gy), in0_block_w=kt,
                out_subblock_h=sub_h, out_subblock_w=sub_w,
                per_core_M=per_core_M, per_core_N=nt,
                fuse_batch=True, fused_activation=None, mcast_in0=False)
            ms = timed(lambda: ttnn.linear(xc, w, compute_kernel_config=ckc, program_config=pc,
                                           memory_config=out_shard), dev, reps=a.reps)
            record("chunked height-sharded bfp8 in0", chunks, ms * chunks, ib // 2 * chunks, ob * chunks)
            ttnn.deallocate(xc)
        except Exception as e:  # noqa: BLE001
            fail("chunked height-sharded bfp8 in0", chunks, e)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"S": S, "c_z": K, "N": N, "M": M, "grid": [gx, gy],
                                 "card": os.environ.get("TT_VISIBLE_DEVICES", "?"),
                                 "rows": rows}, indent=1))
    ok = [r for r in rows if r.get("gb_s")]
    if ok:
        best = max(ok, key=lambda r: r["gb_s"])
        print(f"\nBEST {best['config']} chunks={best['chunks']}: {best['ms_total']:.3f} ms "
              f"{best['gb_s']} GB/s", flush=True)
    print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
