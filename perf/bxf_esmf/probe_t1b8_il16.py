#!/usr/bin/env python3
"""Is the new 16-row bfp8 T1 gather CORRECT? (lever trimul_t1b8_il16)

ESMFold2's T1 key (8, 16, 8) at 512 tokens plans 16-row items, a width `trimul_t1b8` declined until now
(gather.hpp's static_assert), so a and b always left T1 as bf16 and nothing counted the decline. This runs the
real `fused_in_ln` path on that key three ways inside ESMFold2's own --fast lever scope:

  bf16        b8 off                      -> a, b bf16 (the reference arm)
  b8_decline  b8 on, il16 off             -> must STILL be bf16: the gate still declines without the new lever
  b8_il16     b8 on, il16 on              -> a, b bfp8 through the new gather

A gather that misplaces a row, a face or an exponent byte does not read as a small precision cost: it reads as a
collapsed rel-RMS against the bf16 arm. Both arms are also scored against a float64 reference of the same
arithmetic, so a shared error (wrong weight order for this plan's channel groups) shows as BOTH arms being wrong.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

N, C = 512, 256


def fp64_ref(z, lw, lb, wpT, wgT, wgo):
    import torch
    z = z.double()
    mean = z.mean(-1, keepdim=True)
    var = ((z - mean) ** 2).mean(-1, keepdim=True)
    xn = (z - mean) * torch.rsqrt(var + 1e-5) * lw.double() + lb.double()
    g_out = xn @ wgo.double()
    ab = (xn @ wpT.double().t()) * torch.sigmoid(xn @ wgT.double().t())
    return (ab[..., :C].permute(0, 3, 1, 2).contiguous(),
            ab[..., C:].permute(0, 3, 1, 2).contiguous(), g_out)


def rel_rms(x, ref):
    import torch
    d = x.double() - ref
    return float(torch.sqrt((d * d).mean()) / torch.sqrt((ref * ref).mean()))


def main():
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import tenstorrent as T, trimul_tail as TT, esmfold2_runtime as EF

    dev = T.get_device()
    rng = torch.Generator().manual_seed(7)
    z_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
    lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
    lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()
    wpT_t = (torch.randn((2 * C, C), generator=rng) * 0.08).bfloat16()
    wgT_t = (torch.randn((2 * C, C), generator=rng) * 0.08).bfloat16()
    wgo_t = (torch.randn((C, C), generator=rng) * 0.08).bfloat16()
    ref_a, ref_b, ref_g = fp64_ref(z_t, lw_t, lb_t, wpT_t, wgT_t, wgo_t)

    put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z, lw, lb = put(z_t), put(lw_t), put(lb_t)
    wpT, wgT, wgo = put(wpT_t), put(wgT_t), put(wgo_t)

    out = {"key": "(8, 16, 8)", "N": N, "C": C, "arch": str(dev.arch()), "arms": {}}
    base = None
    with EF.fold_scope(True):
        ckc = T._mm_generic.ckc_args(T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)))
        grid = tuple(T.COMPUTE_GRID_MAIN)
        for name, b8, il16 in (("bf16", False, False), ("b8_decline", True, False), ("b8_il16", True, True)):
            t0 = time.time()
            res = TT.fused_in_ln(z, lw, lb, wpT, wgT, wgo, ckc, grid, mask=None, eps=1e-5,
                                 b8=b8, b8_il16=il16)
            ttnn.synchronize_device(dev)
            wall = time.time() - t0
            if res is None:
                out["arms"][name] = {"error": "T1 did not take the call"}
                continue
            a, b, g = res
            rec = {"wall_s": round(wall, 4), "a_dtype": str(a.dtype), "b_dtype": str(b.dtype),
                   "g_dtype": str(g.dtype)}
            at, bt, gt = ttnn.to_torch(a), ttnn.to_torch(b), ttnn.to_torch(g)
            for t in (a, b, g):
                ttnn.deallocate(t)
            rec["rel_rms_vs_fp64"] = {"a": rel_rms(at, ref_a), "b": rel_rms(bt, ref_b), "g": rel_rms(gt, ref_g)}
            rec["finite"] = bool(torch.isfinite(at).all() and torch.isfinite(bt).all())
            if base is None:
                base = (at, bt, gt)
            else:
                ba, bb, bg = base
                rec["vs_bf16_arm"] = {
                    "a_rel_rms": rel_rms(at, ba.double()), "b_rel_rms": rel_rms(bt, bb.double()),
                    "a_max_abs": float((at.float() - ba.float()).abs().max()),
                    "a_ref_max_abs": float(ba.float().abs().max()),
                    "g_bitexact": bool(torch.equal(gt, bg)),
                }
                del ba, bb, bg
                del at, bt, gt
            out["arms"][name] = rec
            print(json.dumps({name: rec}), flush=True)

    ok = (out["arms"].get("b8_decline", {}).get("a_dtype") == "DataType.BFLOAT16"
          and out["arms"].get("b8_il16", {}).get("a_dtype") == "DataType.BFLOAT8_B")
    out["gate_ok"] = ok
    dst = ROOT / "artifacts" / "bxf-esmf" / "t1b8_il16.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps({"gate_ok": ok, "out": str(dst)}), flush=True)


if __name__ == "__main__":
    main()
