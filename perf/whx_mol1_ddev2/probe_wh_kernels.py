#!/usr/bin/env python3
"""Wormhole Galaxy parity + synced microbench probe for ported BH kernels:
  1. opm_prologue (c_m=64, I=512, S=1024/1037, ragged & tok mask)
  2. opm_fused_chunked (c_z=320/448/512, I=J=512, S=1024, resid/no-resid/in-place)
  3. dit_ew_f32 (modes 0/1/2/3 on [512, 1536] bf16)
  4. grid + L1 bank + physical core coordinate audit
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import ttnn

from tt_bio import dit_ew_f32, opm_fused as OF, opm_prologue as OP, tenstorrent as T


def _sync_ms(dev, fn, warm=3, reps=10):
    for _ in range(warm):
        out = fn()
        ttnn.synchronize_device(dev)
        if out is not None and isinstance(out, ttnn.Tensor):
            ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1000.0)
        if out is not None and isinstance(out, ttnn.Tensor):
            ttnn.deallocate(out)
    ts.sort()
    return ts[len(ts) // 2]


def _metrics(got: torch.Tensor, ref: torch.Tensor):
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    diff = (g - r).abs()
    rel_rms = float((diff.pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12)).item())
    g0 = g - g.mean()
    r0 = r - r.mean()
    pcc = float(((g0 * r0).sum() / (g0.norm() * r0.norm() + 1e-12)).item())
    return {"max_abs": float(diff.max().item()), "rel_rms": rel_rms, "pcc": pcc}


def probe_opm_prologue(dev):
    out = []
    for S, I, c_m, mask_kind, chunk_sz in [
        (64, 64, 64, "tok", 64),
        (77, 64, 64, "row_bin", 77),
        (1024, 512, 64, "row_bin", 512),
    ]:
        gen = torch.Generator().manual_seed(1234 + S + I)
        x = torch.randn(S, I, c_m, generator=gen, dtype=torch.bfloat16)
        g = (1.0 + 0.2 * torch.randn(c_m, generator=gen)).to(torch.bfloat16)
        be = (0.1 * torch.randn(c_m, generator=gen)).to(torch.bfloat16)
        wa = (torch.randn(c_m, 32, generator=gen) / math.sqrt(c_m)).to(torch.bfloat16)
        wb = (torch.randn(c_m, 32, generator=gen) / math.sqrt(c_m)).to(torch.bfloat16)
        if mask_kind == "row_bin":
            mask = T.msa_rows_mask(max(1, int(S * 0.8)), S).to(torch.bfloat16)
        else:
            mask = (torch.rand(S, I, 1, generator=gen) > 0.2).to(torch.bfloat16)
        scale = 1.0 / max(1, int(S * 0.8))

        xd = x.double()
        mean = xd.mean(-1, keepdim=True)
        var = ((xd - mean) ** 2).mean(-1, keepdim=True)
        xn = (xd - mean) * torch.rsqrt(var + 1e-5) * g.double() + be.double()
        a_ref = (xn @ wa.double() * mask.double() * scale).permute(1, 2, 0).contiguous()
        b_ref = (xn @ wb.double()).permute(1, 2, 0).reshape(-1, S).contiguous()

        def to_tt(t):
            return ttnn.from_torch(t.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

        g_tt, be_tt, wa_tt, wb_tt = to_tt(g), to_tt(be), to_tt(wa), to_tt(wb)
        w_ab, bias_ab = OP.prepare_weights(g_tt, be_tt, wa_tt, wb_tt)
        chunks_tt = [(to_tt(x[s:s + chunk_sz]), to_tt(mask[s:s + chunk_sz]))
                     for s in range(0, S, chunk_sz)]
        res = OP.run_all(chunks_tt, S, I, w_ab, bias_ab, scale=scale)
        assert res is not None, f"opm_prologue returned None for {(S, I, c_m, mask_kind)}"
        a_tt, b_tt = res
        ttnn.synchronize_device(dev)
        a_got = ttnn.to_torch(a_tt)
        b_got = ttnn.to_torch(b_tt)
        ttnn.deallocate(a_tt)
        ttnn.deallocate(b_tt)

        ms = None
        if S == 1024:
            def _run():
                r = OP.run_all(chunks_tt, S, I, w_ab, bias_ab, scale=scale)
                ttnn.deallocate(r[0])
                ttnn.deallocate(r[1])
            ms = _sync_ms(dev, _run, warm=2, reps=6)

        rec = {"shape": [S, I, c_m, mask_kind], "a": _metrics(a_got, a_ref),
               "b": _metrics(b_got, b_ref), "ms": ms}
        out.append(rec)
        print("PROLOGUE", json.dumps(rec), flush=True)
        for xc, mc in chunks_tt:
            ttnn.deallocate(xc)
            ttnn.deallocate(mc)
        for t in (g_tt, be_tt, wa_tt, wb_tt, w_ab, bias_ab):
            ttnn.deallocate(t)
    return out


def probe_opm_fused_chunked(dev):
    out = []
    budget = OF._l1_budget()
    for I, J, S, c_z, has_resid, in_place in [
        (64, 64, 160, 128, False, False),
        (64, 64, 160, 128, True, True),
        (512, 512, 1024, 320, True, False),
        (512, 512, 1024, 448, True, True),
        (512, 512, 1024, 512, True, False),
    ]:
        cfg = OF._pick_chunked_cfg(c_z // 32, has_resid, budget=budget)
        gen = torch.Generator().manual_seed(4321 + I + S + c_z + int(has_resid))
        a_h = (torch.randn((I, 32, S), generator=gen, dtype=torch.bfloat16) * (0.25 / (S ** 0.5))).to(torch.bfloat16)
        b_h = (torch.randn((J * 32, S), generator=gen, dtype=torch.bfloat16) * 0.25).to(torch.bfloat16)
        w_h = (torch.randn((1024, c_z), generator=gen, dtype=torch.bfloat16) * 0.05).to(torch.bfloat16)
        bias_h = (torch.randn((c_z,), generator=gen, dtype=torch.bfloat16) * 0.05).to(torch.bfloat16)
        bias_rep_h = bias_h.unsqueeze(0).expand(32, c_z).contiguous()
        z_h = (torch.randn((1, I, J, c_z), generator=gen, dtype=torch.bfloat16) * 0.1).to(torch.bfloat16) if has_resid else None

        def to_tt(t):
            return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        a_tt, b_tt, w_tt, br_tt = to_tt(a_h), to_tt(b_h), to_tt(w_h), to_tt(bias_rep_h)
        z_tt = to_tt(z_h) if has_resid else None
        why = OF.eligible_chunked(a_tt, b_tt, w_tt, br_tt, z_tt, I, J, c_z)
        assert why is None, f"eligible_chunked declined: {why}"
        z_out = OF.run(a_tt, b_tt, w_tt, br_tt, z_tt, I, J, c_z,
                       in_place=in_place, allow_chunked=True)
        assert z_out is not None, f"opm_fused_chunked returned None for {(I, J, S, c_z)}"
        ttnn.synchronize_device(dev)
        got = ttnn.to_torch(z_out)

        # Float64 ref (small slice for 512x512 to stay fast on CPU)
        if I <= 64:
            O = torch.einsum("ics,jds->ijcd", a_h.double(), b_h.double().reshape(J, 32, S)).reshape(I, J, 1024)
            ref = (O @ w_h.double() + bias_h.double() + (z_h[0].double() if has_resid else 0.0)).unsqueeze(0)
            m = _metrics(got, ref)
        else:
            O = torch.einsum("ics,jds->ijcd", a_h[:32].double(), b_h[:32 * 32].double().reshape(32, 32, S)).reshape(32, 32, 1024)
            ref = (O @ w_h.double() + bias_h.double() + (z_h[0, :32, :32].double() if has_resid else 0.0)).unsqueeze(0)
            m = _metrics(got[:, :32, :32, :], ref)
        if z_out is not z_tt:
            ttnn.deallocate(z_out)

        ms = None
        if I == 512:
            def _run():
                return OF.run(a_tt, b_tt, w_tt, br_tt, z_tt, I, J, c_z,
                              in_place=False, allow_chunked=True)
            ms = _sync_ms(dev, _run, warm=2, reps=5)

        rec = {"shape": [I, J, S, c_z], "has_resid": has_resid, "in_place": in_place,
               "cfg": list(cfg), "l1_bytes": OF._chunked_l1_bytes(*cfg, c_z // 32, has_resid),
               "budget": budget, "metrics": m, "ms": ms}
        out.append(rec)
        print("OPM_FUSED_CHUNKED", json.dumps(rec), flush=True)
        for t in (a_tt, b_tt, w_tt, br_tt, z_tt):
            if t is not None:
                ttnn.deallocate(t)
    return out


def probe_dit_ew_f32(dev):
    out = []
    gen = torch.Generator().manual_seed(999)
    a_h = (torch.randn((512, 1536), generator=gen) * 2.0).to(torch.bfloat16)
    b_h = (torch.randn((512, 1536), generator=gen) * 2.0).to(torch.bfloat16)
    g_h = (torch.randn((512, 1536), generator=gen) * 3.0).to(torch.bfloat16)

    def to_tt(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    specs = [
        ("sigmoid", torch.sigmoid(g_h.double()),
         lambda: dit_ew_f32.sigmoid_inplace(to_tt(g_h))),
        ("mul_sigmoid", a_h.double() * torch.sigmoid(g_h.double()),
         lambda: dit_ew_f32.mul_sigmoid_inplace(to_tt(a_h), to_tt(g_h))),
        ("mul_silu", a_h.double() * torch.nn.functional.silu(g_h.double()),
         lambda: dit_ew_f32.mul_silu_inplace(to_tt(a_h), to_tt(g_h))),
        ("swiglu3", (a_h.double() * b_h.double()) * torch.nn.functional.silu(g_h.double()),
         lambda: dit_ew_f32.swiglu3_inplace(to_tt(a_h), to_tt(b_h), to_tt(g_h))),
    ]
    for name, ref, fn in specs:
        t = fn()
        assert t is not None, f"dit_ew_f32.{name} returned None"
        ttnn.synchronize_device(dev)
        got = ttnn.to_torch(t)
        ttnn.deallocate(t)
        ref_bf16 = ref.to(torch.bfloat16)
        exact = float((got == ref_bf16).float().mean().item())
        rec = {"op": name, "metrics": _metrics(got, ref), "exact_bf16_frac": exact}
        out.append(rec)
        print("DIT_EW_F32", json.dumps(rec), flush=True)
    return out


def main():
    dev = T.get_device()
    gs = dev.compute_with_storage_grid_size()
    bank = T._l1_bank_bytes()
    col0 = [(int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).x),
             int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y))
            for y in range(gs.y)]
    row0 = [(int(dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x),
             int(dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).y))
            for x in range(gs.x)]
    meta = {"arch": T.arch_name(), "grid": [gs.x, gs.y], "l1_bank_bytes": bank,
            "opm_l1_budget": OF._l1_budget(), "phys_col0": col0, "phys_row0": row0}
    print("META", json.dumps(meta), flush=True)

    res = {"meta": meta}
    res["opm_prologue"] = probe_opm_prologue(dev)
    res["opm_fused_chunked"] = probe_opm_fused_chunked(dev)
    res["dit_ew_f32"] = probe_dit_ew_f32(dev)
    Path("wh_kernel_probe.json").write_text(json.dumps(res, indent=2))
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
