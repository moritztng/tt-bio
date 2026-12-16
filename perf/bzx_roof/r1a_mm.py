"""R1a: the trimul contraction at 512 on the whole grid instead of 64 of 110 cores.

Production pins `MatmulMultiCoreReuseMultiCastProgramConfig` with per_core 2x2 tiles on the 11x10 grid,
so a 16x16-tile output covers 8x8 = 64 cores and the 128 channels walk through them serially.
`MatmulMultiCoreReuseProgramConfig` gives each (channel, per_core_M row band) its own core instead:
per_core_M 8 is 256 blocks (3 rounds, 78 %), 4 is 512 (5 rounds, 93 %), at the price of re-reading
in1 16/per_core_M times. Same in0_block_w as production, so the K order a tile sees is the same and
the arms should be torch.equal; checked, not assumed.

Interleaved round-robin in one process, every rep fenced by synchronize_device, AICLK sampled
between reps (the region is ~1 ms, so the sample brackets it). Run under benchlock.
"""
import json
import statistics as st
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this worktree's tt_bio, not the shared checkout
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import clocksample

torch.set_grad_enabled(False)
import ttnn
import tt_bio.tenstorrent as T

dev = T.get_device()
DRAM = ttnn.DRAM_MEMORY_CONFIG
S, C = 512, 128
SLT = S // 32
GRID = tuple(T.COMPUTE_GRID_MAIN)
base = T._triangle_mul_program_config(SLT, T._trimul_ibw_full(), T._trimul_subblock(), False)
IBW = base.in0_block_w
print("grid", GRID, "base", type(base).__name__, "ibw", IBW, "pcM", base.per_core_M, "pcN", base.per_core_N,
      flush=True)


# argv[2] "k": bf16 only, smaller K blocks so the whole-grid plan fits L1 (K order moves: equal is not expected);
# "ta": the ending variant's transpose_a instead of transpose_b.
MODE = sys.argv[2] if len(sys.argv) > 2 else ""
TA = MODE.endswith("ta")


def reuse(pcm, ibw=None):
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=GRID, in0_block_w=ibw or IBW, out_subblock_h=1, out_subblock_w=4,
        per_core_M=pcm, per_core_N=SLT)


res = {"grid": GRID, "ibw": IBW, "arms": {}}
DTS = (("bf16", ttnn.bfloat16),) if MODE.startswith("k") else (("bf16", ttnn.bfloat16), ("bfp8", ttnn.bfloat8_b))
for dname, dt in DTS:
    for ckname, fid in (("HiFi2", ttnn.MathFidelity.HiFi2), ("HiFi4", ttnn.MathFidelity.HiFi4)):
        ckc = ttnn.types.BlackholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        a = ttnn.from_torch(torch.randn(1, C, S, S).bfloat16(), layout=ttnn.TILE_LAYOUT, device=dev,
                            dtype=dt, memory_config=DRAM)
        b = ttnn.from_torch(torch.randn(1, C, S, S).bfloat16(), layout=ttnn.TILE_LAYOUT, device=dev,
                            dtype=dt, memory_config=DRAM)
        arms = ({"base_mcast2d": base, "reuse_m8_k4": reuse(8, 4), "reuse_m8_k2": reuse(8, 2),
                 "reuse_m16_k2": reuse(16, 2), "reuse_m16_k1": reuse(16, 1)} if MODE.startswith("k") else
                {"base_mcast2d": base, "reuse_m16": reuse(16), "reuse_m8": reuse(8), "reuse_m4": reuse(4),
                 "reuse_m2": reuse(2)})
        ok, ref = {}, None
        for name, pc in arms.items():
            try:
                o = ttnn.matmul(a, b, compute_kernel_config=ckc, memory_config=DRAM, program_config=pc,
                                dtype=ttnn.bfloat16, transpose_a=TA, transpose_b=not TA)
                ttnn.synchronize_device(dev)
            except Exception as e:                                                  # noqa: BLE001
                print(dname, ckname, name, "REFUSED", str(e)[:160], flush=True)
                res["arms"][f"{dname}/{ckname}/{name}"] = {"refused": str(e)[:300]}
                continue
            h = ttnn.to_torch(o).float()
            ttnn.deallocate(o)
            if ref is None:
                ref = h
            ok[name] = (pc, bool(torch.equal(h, ref)), float((h - ref).abs().max()))
        ts = {n: [] for n in ok}
        with clocksample.during(period=0.2) as cs:
          for rep in range(12):
            for name, (pc, _, _) in ok.items():
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                o = ttnn.matmul(a, b, compute_kernel_config=ckc, memory_config=DRAM, program_config=pc,
                                dtype=ttnn.bfloat16, transpose_a=TA, transpose_b=not TA)
                ttnn.synchronize_device(dev)
                if rep >= 2:
                    ts[name].append((time.perf_counter() - t0) * 1e3)
                ttnn.deallocate(o)
        c0 = cs.summary().get(0) or {}
        clk = {k: c0.get(k) for k in ("median", "min", "max", "n")}
        b0 = st.median(ts["base_mcast2d"]) if "base_mcast2d" in ts else None
        for name, (_, eq, mx) in ok.items():
            m = st.median(ts[name])
            print(f"{dname} {ckname} {name:13s} {m:7.4f} ms  equal={eq} max_abs={mx:.3g}"
                  + (f"  {b0 / m:.4f}x vs base" if b0 else "") + f"  aiclk={clk}", flush=True)
            res["arms"][f"{dname}/{ckname}/{name}"] = {"ms": m, "samples": ts[name], "equal": eq,
                                                       "max_abs": mx, "aiclk": clk}
        ttnn.deallocate(a)
        ttnn.deallocate(b)
json.dump(res, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
