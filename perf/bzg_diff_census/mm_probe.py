#!/usr/bin/env python3
"""Op probe of the B=8 diffusion step's big linears: where an M = 4096 linear's time goes, and what a program config buys.

Shapes are the served ones from the census (out/dc_c0.json): token qkv 768->3072 (+bias), token transition
768->1536, cond block 768->36864 with bias + sigmoid and without. Per shape, synced median over --reps:
  served     ttnn.linear(core_grid=CORE_GRID_MAIN), HiFi4, fp32 dest, packer L1 acc (the token DiT's config)
  hifi2/lofi same at lower fidelity (compute side shrinks, data movement does not)
  in0_l1     activation interleaved in L1 instead of DRAM (DRAM read of in0 removed)
  out_l1     output in L1 where it fits (DRAM write removed)
  w_bfp8     weight in bfp8 (weight read bytes ~halved)
  cfg_*      explicit 2D multicast program configs over an 8 x 8 grid with in0_block_w in (2, 4, 8)
Outputs are compared to `served` by max abs difference, so a config that changes the answer says so.

    TT_VISIBLE_DEVICES=3 python3 perf/bzg_diff_census/mm_probe.py --out out/mm_c3.json
"""
from __future__ import annotations

import argparse, json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "perf"):
    sys.path.insert(0, str(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--shapes", default="token_qkv,token_trans,cond_sig,cond_plain")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from clocksample import during
    dev = T.get_device()
    sync = lambda: ttnn.synchronize_device(dev)
    base = ttnn.types.BlackholeComputeKernelConfig
    ckc = lambda f: base(math_fidelity=getattr(ttnn.MathFidelity, f), math_approx_mode=False,
                         fp32_dest_acc_en=True, packer_l1_acc=True)
    L1 = ttnn.L1_MEMORY_CONFIG
    shapes = {"token_qkv": (768, 3072, True, None), "token_trans": (768, 1536, False, None),
              "cond_sig": (768, 36864, True, "sigmoid"), "cond_plain": (768, 36864, False, None)}
    M = 8 * 512
    torch.manual_seed(0)
    res = dict(visible=os.environ.get("TT_VISIBLE_DEVICES"), M=M, grid=[T.CORE_GRID_MAIN.x, T.CORE_GRID_MAIN.y],
               shapes={})

    def bench(fn):
        r = fn(); sync()
        ts = []
        for _ in range(a.reps):
            ttnn.deallocate(r)
            sync(); t0 = time.perf_counter(); r = fn(); sync(); ts.append(time.perf_counter() - t0)
        return r, round(1e3 * statistics.median(ts), 4)

    with during(period=0.5) as clk:
        for name, (K, N, has_b, act) in ((k, shapes[k]) for k in a.shapes.split(",")):
            xt = torch.randn(8, 512, K) * 0.5
            wt = torch.randn(K, N) / K ** 0.5
            bt = torch.randn(N) * 0.1
            x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            w = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            w8 = ttnn.from_torch(wt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            b = ttnn.from_torch(bt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) if has_b else None
            kw = dict(bias=b, activation=act)
            arms = {
                "served": lambda: ttnn.linear(x, w, compute_kernel_config=ckc("HiFi4"), core_grid=T.CORE_GRID_MAIN, **kw),
                "hifi2": lambda: ttnn.linear(x, w, compute_kernel_config=ckc("HiFi2"), core_grid=T.CORE_GRID_MAIN, **kw),
                "lofi": lambda: ttnn.linear(x, w, compute_kernel_config=ckc("LoFi"), core_grid=T.CORE_GRID_MAIN, **kw),
                "w_bfp8": lambda: ttnn.linear(x, w8, compute_kernel_config=ckc("HiFi4"), core_grid=T.CORE_GRID_MAIN, **kw),
            }
            # the in-fold call: no core_grid, ttnn picks the program config (the DiT conditioning block)
            arms["auto_grid"] = lambda: ttnn.linear(x, w, compute_kernel_config=ckc("HiFi4"), **kw)
            xl = ttnn.to_memory_config(x, L1)
            arms["in0_l1"] = lambda: ttnn.linear(xl, w, compute_kernel_config=ckc("HiFi4"), core_grid=T.CORE_GRID_MAIN, **kw)
            if N <= 3072:
                arms["out_l1"] = lambda: ttnn.linear(x, w, compute_kernel_config=ckc("HiFi4"), core_grid=T.CORE_GRID_MAIN,
                                                     memory_config=L1, **kw)
            mt, kt, nt = M // 32, K // 32, N // 32
            for gx, gy in ((8, 8), (11, 10)):
                pm, pn = -(-mt // gy), -(-nt // gx)
                sw = max(w_ for w_ in (4, 3, 2, 1) if pn % w_ == 0)
                for bw in (2, 4, 8):
                    if kt % bw:
                        continue
                    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                        compute_with_storage_grid_size=(gx, gy), in0_block_w=bw, out_subblock_h=1, out_subblock_w=sw,
                        per_core_M=pm, per_core_N=pn, transpose_mcast=False,
                        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID) if act else None)
                    arms[f"cfg_{gx}x{gy}_bw{bw}"] = (lambda pc=pc: ttnn.linear(
                        x, w, bias=b, compute_kernel_config=ckc("HiFi4"), program_config=pc))
            ref = None
            cell = {"K": K, "N": N, "bias": has_b, "act": act,
                    "gflop": round(2 * M * K * N / 1e9, 2),
                    "mb_min": round((M * K + K * N + M * N) * 2 / 1e6, 1)}
            for arm, fn in arms.items():
                try:
                    r, ms = bench(fn)
                    o = ttnn.to_torch(r).float()
                    ttnn.deallocate(r)
                    if ref is None:
                        ref = o
                    cell[arm] = dict(ms=ms, max_abs_vs_served=round(float((o - ref).abs().max()), 5))
                except Exception as e:  # noqa: BLE001
                    cell[arm] = dict(error=f"{type(e).__name__}: {e}"[:240])
                print(name, arm, json.dumps(cell[arm]), flush=True)
            res["shapes"][name] = cell
            for t in (x, w, w8, xl) + ((b,) if b is not None else ()):
                ttnn.deallocate(t)
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    res["clock_line"] = clk.line()
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(res["clock_line"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
