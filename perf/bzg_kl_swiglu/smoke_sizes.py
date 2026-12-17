#!/usr/bin/env python3
"""Multi-size correctness and OOM smoke across S = 256, 384, 512, 768, 1024 on Blackhole."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]


def main() -> int:
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, pair_swiglu_ws as PWS, permute_back_pk as PB
    import tt_bio.tenstorrent as T

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    C, H_TR = 128, 512
    results = []
    try:
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        gen = torch.Generator().manual_seed(911)
        rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
        w_tr = {
            "norm.weight": (1 + rand(C) / 10).bfloat16().float(),
            "norm.bias": (rand(C) / 10).bfloat16().float(),
            "fc1.weight": (rand(H_TR, C) / C**0.5).bfloat16().float(),
            "fc2.weight": (rand(H_TR, C) / C**0.5).bfloat16().float(),
            "fc3.weight": (rand(C, H_TR) / H_TR**0.5).bfloat16().float(),
        }
        with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
            tr_mod = T.Transition(w_tr, cfg)

        for S in (256, 384, 512, 768, 1024):
            z_t = rand(1, S, S, C).bfloat16().float()
            z = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # 1. Transition: poly6 bit-exact check (WS_OPT=False vs True) + lut2 finite/rel_rms
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) - {"ws_lut2", "ws_lofi"}):
                PWS.WS_OPT = False; PWS._CACHE.clear()
                y_ref = tr_mod(ttnn.clone(z), add_to_input=True)
                ttnn.synchronize_device(dev)
                r_ref = ttnn.to_torch(y_ref).reshape(1, S, S, C).contiguous()
                ttnn.deallocate(y_ref)
                PWS.WS_OPT = True; PWS._CACHE.clear()
                y_opt = tr_mod(ttnn.clone(z), add_to_input=True)
                ttnn.synchronize_device(dev)
                r_opt = ttnn.to_torch(y_opt).reshape(1, S, S, C).contiguous()
                ttnn.deallocate(y_opt)
            with T.lever_scope((set(boltz2.BH_LEVERS_NORMAL) | {"ws_lut2"}) - {"ws_lofi"}):
                y_lut = tr_mod(ttnn.clone(z), add_to_input=True)
                ttnn.synchronize_device(dev)
                r_lut = ttnn.to_torch(y_lut).reshape(1, S, S, C).contiguous()
                ttnn.deallocate(y_lut)
            lut_rel = float((r_lut.float() - r_ref.float()).pow(2).mean().sqrt() / r_ref.float().pow(2).mean().sqrt())
            ws_eq = bool(torch.equal(r_ref, r_opt))
            ws_ok = ws_eq and bool(torch.isfinite(r_lut).all()) and lut_rel < 0.01
            ttnn.deallocate(z)

            # 2. permute_back_pk (DRAM at all sizes; L1 at S <= 512)
            x_t = rand(1, C, S, S).bfloat16().float()
            mem = ttnn.L1_MEMORY_CONFIG if S <= 512 else ttnn.DRAM_MEMORY_CONFIG
            x_pb = ttnn.from_torch(x_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, device=dev, memory_config=mem)
            o_pb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, S, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, mem)
            PB.WG = 4; PB.RR = 0; PB._CACHE.clear()
            PB.permute_back_pk(x_pb, o_pb, grid)
            ttnn.synchronize_device(dev)
            pb0 = ttnn.to_torch(o_pb).contiguous()
            PB.WG = None; PB.RR = 0; PB._CACHE.clear()
            PB.permute_back_pk(x_pb, o_pb, grid)
            ttnn.synchronize_device(dev)
            pb1 = ttnn.to_torch(o_pb).contiguous()
            ttnn.deallocate(x_pb); ttnn.deallocate(o_pb)
            pb_eq = bool(torch.equal(pb0, pb1))

            row = dict(S=S, ws_opt_eq=ws_eq, lut2_rel=round(lut_rel, 6), ws_ok=ws_ok, pb_eq=pb_eq)
            results.append(row)
            print(json.dumps(row), flush=True)
            assert ws_ok and pb_eq, f"FAILED at S={S}: {row}"
    finally:
        ttnn.close_device(dev)
    print(json.dumps({"ALL_PASS": True, "sizes": [r["S"] for r in results]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
