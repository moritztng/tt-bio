"""A/B test + bit-exactness verification for bmm_res SPLIT_A (dual-RISC a/b split)."""
from __future__ import annotations

import os
import statistics
import time

import torch
import ttnn

from tt_bio import bmm_res, tenstorrent as TT, trimul_tail


def _aiclk(chip: int) -> int:
    try:
        import subprocess
        out = subprocess.check_output(
            ["tt-smi", "-s"], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
        import json
        d = json.loads(out)
        return int(d["device_info"][chip]["telemetry"]["aiclk"])
    except Exception:
        return -1


def _time_fn(dev, fn, n=12):
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        out = fn()
        ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1000.0 / n


def main():
    chip = int(os.environ.get("BZG_CHIP", "23"))
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(42)
        S, C = 512, 128
        a_h = torch.randn(1, C, S, S, dtype=torch.bfloat16) * 0.2
        b_h = torch.randn(1, C, S, S, dtype=torch.bfloat16) * 0.2
        a_l1 = ttnn.from_torch(a_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        b_dr = ttnn.from_torch(b_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )

        for name, ta, tb, base_kw, new_kw in [
            ("out_TA0_TB1", False, True,
             dict(split=2, depth=2, a_depth=1, ta_ag=0, budget=602000, tail_split=4),
             dict(split=2, depth=None, a_depth=2, ta_ag=0, budget=602000, tail_split=4)),
            ("in_TA1_TB0", True, False,
             dict(split=2, depth=1, a_depth=2, ta_ag=4, budget=580 * 1024, tail_split=4),
             dict(split=2, depth=None, a_depth=2, ta_ag=4, budget=602000, tail_split=4)),
        ]:
            # Bit-exactness check
            bmm_res.SPLIT_A = False
            ref_t = bmm_res.matmul(a_l1, b_dr, compute_kernel_config=ckc,
                                   transpose_a=ta, transpose_b=tb,
                                   out_dtype=ttnn.bfloat8_b,
                                   out_memory_config=ttnn.L1_MEMORY_CONFIG, **base_kw)
            ref = ttnn.to_torch(ref_t).float()
            ttnn.deallocate(ref_t)

            bmm_res.SPLIT_A = True
            new_t = bmm_res.matmul(a_l1, b_dr, compute_kernel_config=ckc,
                                   transpose_a=ta, transpose_b=tb,
                                   out_dtype=ttnn.bfloat8_b,
                                   out_memory_config=ttnn.L1_MEMORY_CONFIG, **new_kw)
            got = ttnn.to_torch(new_t).float()
            ttnn.deallocate(new_t)

            exact = bool(torch.equal(ref, got))
            maxdiff = float((ref - got).abs().max().item())
            print(f"[{name}] bit_exact={exact} max_abs_diff={maxdiff:.6g}", flush=True)
            assert exact, f"{name} NOT bit-exact! max_abs_diff={maxdiff}"

            # Warmup both arms
            def run_base():
                bmm_res.SPLIT_A = False
                return bmm_res.matmul(a_l1, b_dr, compute_kernel_config=ckc,
                                      transpose_a=ta, transpose_b=tb,
                                      out_dtype=ttnn.bfloat8_b,
                                      out_memory_config=ttnn.L1_MEMORY_CONFIG, **base_kw)

            def run_new():
                bmm_res.SPLIT_A = True
                return bmm_res.matmul(a_l1, b_dr, compute_kernel_config=ckc,
                                      transpose_a=ta, transpose_b=tb,
                                      out_dtype=ttnn.bfloat8_b,
                                      out_memory_config=ttnn.L1_MEMORY_CONFIG, **new_kw)

            for _ in range(3):
                ttnn.deallocate(run_base())
                ttnn.deallocate(run_new())

            # Interleaved A/B timing
            t_base, t_new, clks = [], [], []
            for rep in range(8):
                if rep % 2 == 0:
                    t_base.append(_time_fn(dev, run_base))
                    t_new.append(_time_fn(dev, run_new))
                else:
                    t_new.append(_time_fn(dev, run_new))
                    t_base.append(_time_fn(dev, run_base))
                clks.append(_aiclk(chip))

            mb = statistics.median(t_base)
            mn = statistics.median(t_new)
            print(
                f"[{name}] base={mb:.4f} ms  split_a={mn:.4f} ms  delta={mn - mb:+.4f} ms "
                f"({(mn - mb) * 272 / 1000:+.4f} s/fold for 272 calls)  aiclk={clks}",
                flush=True,
            )

        # Also test ablations under SPLIT_A=True to see new binding pipe
        print("\n--- SPLIT_A=True ablations ---", flush=True)
        bmm_res.SPLIT_A = True
        for name, ta, tb, kw in [
            ("out_TA0_TB1", False, True,
             dict(split=2, depth=None, a_depth=2, ta_ag=0, budget=602000, tail_split=4)),
            ("in_TA1_TB0", True, False,
             dict(split=2, depth=None, a_depth=2, ta_ag=4, budget=602000, tail_split=4)),
        ]:
            for lbl, abl in [("real", 0), ("no_mm", 1), ("no_wr", 2), ("no_a", 4), ("no_b", 8), ("dm_only", 1), ("comp_only", 14)]:
                fn = lambda abl=abl, ta=ta, tb=tb, kw=kw: bmm_res.matmul(
                    a_l1, b_dr, compute_kernel_config=ckc,
                    transpose_a=ta, transpose_b=tb,
                    out_dtype=ttnn.bfloat8_b,
                    out_memory_config=ttnn.L1_MEMORY_CONFIG, abl=abl, **kw
                )
                ttnn.deallocate(fn())
                vals = [_time_fn(dev, fn, n=10) for _ in range(4)]
                print(f"  {name} {lbl:10s}: {statistics.median(vals):.4f} ms", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
