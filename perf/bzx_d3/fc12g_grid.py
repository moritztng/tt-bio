#!/usr/bin/env python3
"""Price D3a: the token DiT transition's fc12g pass (silu(a w_gt) * (a w_sw) * (a w_ab), 3 x [768, 1536]) on the
8 x 8 grid `_transition_shard_grid` allows (64 cores, pm 2, pn 6) against 10 x 8 (80 cores, pm 2, pn 5) with each
weight zero-padded to 1600 columns. Then b_to_a ([1536, 768]) as it ships (sharded on 8 x 8) against two ways to
feed it from the 10 x 8 hidden: re-shard to DRAM and an interleaved linear, or a sharded linear on 10 x 8 with
w_ba zero-padded to [1600, 960] (output sliced back to 768). Device time is a captured trace replayed back to back
(op_probe.dev_time); AICLK sampled during. Every padded arm is compared bit for bit with the shipped one."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()
from tt_bio import metal_overlay  # noqa: E402

metal_overlay.enable(("silu_f32",))
import torch  # noqa: E402
import ttnn  # noqa: E402
import clocksample  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio.mm_generic import tile_bytes  # noqa: E402
from perf.spd_difflin.op_probe import dev_time  # noqa: E402

N, D, H = 512, 768, 1536


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = ttnn.open_device(device_id=0)
    res = {"cells": []}
    try:
        torch.manual_seed(0)
        ckc = ttnn.types.BlackholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        x = up(torch.randn(1, N, D).bfloat16())
        gt, sw, ab = [(torch.randn(D, H) * 0.04).bfloat16() for _ in range(3)]
        ba = (torch.randn(H, D) * 0.03).bfloat16()

        def setup(gx, gy, hp):
            pad = lambda w: torch.nn.functional.pad(w, (0, hp - H))
            w3 = up(T._fc12_interleave(pad(gt), pad(sw), pad(ab), gx=gx))
            pm, pn = N // 32 // gy, hp // 32 // gx
            cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                                   ttnn.ShardSpec(cores, [pm * 32, pn * 32], ttnn.ShardOrientation.ROW_MAJOR))
            bw = T._dit_fc123g_kb(pm, pn, D // 32, T._transition_kb("fc1", D // 32), True,
                                  tile_bytes(x.dtype), tile_bytes(w3.dtype), tile_bytes(x.dtype))
            fc = lambda: T._fc12g(x, w3, mc, pm, pn, bw, gx, gy, ckc, x.dtype, products=3,
                                  defines={"FC12G_MUL_SFPU": "1"})
            return fc, pm, pn, bw

        def cell(name, fn, ref=None):
            o = fn()
            t = ttnn.to_torch(o).float()
            ttnn.deallocate(o)
            us, spread, _ = dev_time(dev, fn)
            r = dict(arm=name, us=round(us, 2), spread=round(spread, 4))
            if ref is not None:
                r["bit_exact"] = bool(torch.equal(t[..., :ref.shape[-1]], ref))
                r["max_abs"] = float((t[..., :ref.shape[-1]] - ref).abs().max())
            res["cells"].append(r)
            print(r, flush=True)
            return t

        with clocksample.during(period=0.2) as clk:
            fc8, pm8, pn8, bw8 = setup(8, 8, H)
            fc10, pm10, pn10, bw10 = setup(10, 8, 1600)
            res["cfg"] = dict(g8=(pm8, pn8, bw8), g10=(pm10, pn10, bw10))
            h8 = cell("fc12g_8x8", fc8)
            cell("fc12g_10x8_pad1600", fc10, h8)

            wba8 = up(ba)
            cfg8 = T._shard_mm_cfg(8, 8, pm8, pn8, D // 32 // 8)

            def full8():
                h = fc8()
                o = ttnn.linear(h, wba8, program_config=cfg8, compute_kernel_config=ckc, dtype=x.dtype,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(h)
                return o
            o8 = cell("fc12g+b_to_a_8x8", full8)

            wba_k = up(torch.nn.functional.pad(ba, (0, 0, 0, 1600 - H)))

            def full10_dram():
                h = fc10()
                hd = ttnn.sharded_to_interleaved(h, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(h)
                o = ttnn.linear(hd, wba_k, compute_kernel_config=ckc, dtype=x.dtype, core_grid=ttnn.CoreGrid(y=10, x=11))
                ttnn.deallocate(hd)
                return o
            cell("fc12g_10x8+dram+b_to_a", full10_dram, o8)

            wba_kn = up(torch.nn.functional.pad(ba, (0, 960 - D, 0, 1600 - H)))
            cfg10 = T._shard_mm_cfg(10, 8, pm10, pn10, 3)

            def full10_shard():
                h = fc10()
                o = ttnn.linear(h, wba_kn, program_config=cfg10, compute_kernel_config=ckc, dtype=x.dtype,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(h)
                return o
            try:
                cell("fc12g_10x8+b_to_a_10x8_pad960", full10_shard, o8)
            except Exception as e:  # noqa: BLE001
                res["cells"].append(dict(arm="fc12g_10x8+b_to_a_10x8_pad960", error=str(e)[:300]))
                print("shard b_to_a refused", str(e)[:300], flush=True)
        res["aiclk"] = clk.summary() if hasattr(clk, "summary") else None
    finally:
        ttnn.close_device(dev)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
