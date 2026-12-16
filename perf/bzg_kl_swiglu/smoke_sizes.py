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
    from tt_bio import boltz2, mm_generic as MG, pair_swiglu_ws as PWS, permute_back_pk as PB, triatt_ln as TLN
    import tt_bio.tenstorrent as T

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    C, H_TR, H_APB = 128, 512, 16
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
        w_apb = {
            "proj_z.0.weight": (1 + rand(C) / 10).bfloat16().float(),
            "proj_z.0.bias": (rand(C) / 10).bfloat16().float(),
            "proj_z.1.weight": (rand(H_APB, C) / C**0.5).bfloat16().float(),
            "proj_q.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "proj_k.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "proj_v.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "proj_g.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "proj_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "proj_q.bias": (rand(C) / 10).bfloat16().float(),
            "proj_s.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }
        with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
            tr_mod = T.Transition(w_tr, cfg)
            apb_mod = T.AttentionPairBias(C // H_APB, H_APB, True, False, w_apb, cfg)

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

            # 2. APB head_major vs plain apb_ln + permute (bit-exact!)
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
                zr = ttnn.reshape(z, (S, S, C))
                zb = TLN.ln_proj(zr, apb_mod.z_norm_weight, apb_mod.z_norm_bias, apb_mod.z_weight,
                                 MG.ckc_args(cfg), grid, head_major=False)
                yp = ttnn.permute(ttnn.reshape(zb, (1, S, S, H_APB)), (0, 3, 1, 2))
                ttnn.deallocate(zb)
                yhm = apb_mod._pair_bias(z)
                ttnn.synchronize_device(dev)
                rp = ttnn.to_torch(yp).reshape(1, H_APB, S, S).contiguous()
                rhm = ttnn.to_torch(yhm).reshape(1, H_APB, S, S).contiguous()
                ttnn.deallocate(yp); ttnn.deallocate(yhm)
            apb_eq = bool(torch.equal(rp, rhm))
            ttnn.deallocate(z)

            # 3. permute_back_pk (DRAM at all sizes; L1 at S <= 512)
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

            row = dict(S=S, ws_opt_eq=ws_eq, lut2_rel=round(lut_rel, 6), ws_ok=ws_ok, apb_hm_eq=apb_eq, pb_eq=pb_eq)
            results.append(row)
            print(json.dumps(row), flush=True)
            assert ws_ok and apb_eq and pb_eq, f"FAILED at S={S}: {row}"
    finally:
        ttnn.close_device(dev)
    print(json.dumps({"ALL_PASS": True, "sizes": [r["S"] for r in results]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
