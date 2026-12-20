"""On-card unit correctness + micro-benchmark for `tt_bio.rfd4_pair_init` on WH (.108) and BH (qb2)."""
from __future__ import annotations

import argparse
import os
import subprocess
import time

import torch


def _sample_aiclk() -> str:
    try:
        out = subprocess.check_output(
            ["tt-smi", "-s"], stderr=subprocess.DEVNULL, text=True, timeout=5
        )
        for line in out.splitlines():
            if "aiclk" in line.lower():
                return line.strip()
    except Exception:
        pass
    return "aiclk=?"


def _ref_z(w_dist, palette, sid, coords, edges, ln_w, gamma, beta, mask, eps1=1e-5, eps2=1e-5):
    # Float64 reference matching PairSplit.assemble + padding mask.
    dx = coords[:, :, None, :] - coords[:, None, :, :]
    d = torch.sqrt((dx[..., 0].double() ** 2 + dx[..., 2].double() ** 2) + dx[..., 1].double() ** 2)
    bins = torch.bucketize(d.float(), edges, right=False)
    b, n = coords.shape[0], coords.shape[1]
    sid_full = sid.expand(b, n, n) if sid.shape[0] == 1 else sid
    x = palette.double()[sid_full.long()] + w_dist.double()[bins]
    w2 = ln_w.double() ** 2
    r1sq = 1.0 / ((x * x).mean(dim=-1) + eps1)
    r2sq = 1.0 / (((x * x) * w2).mean(dim=-1) * r1sq + eps2)
    scale = (r1sq * r2sq).sqrt()
    wg = ln_w.double() * gamma.double()
    out = x * scale[..., None] * wg[:, None, None, :] + beta.double()[:, None, None, :]
    if mask is not None:
        m = mask.double()
        out = out * (m[:, :, None, None] * m[:, None, :, None])
    return out, bins, scale


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.double() - b.double()).pow(2).mean().sqrt().item()
    denom = b.double().pow(2).mean().sqrt().item() + 1e-12
    return diff / denom


def run_tests(args):
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    from tt_bio.pair_build import pair_build
    from tt_bio.rfd4_pair_init import edges_sq_thresholds, rfd4_pair_init
    from tt_bio.tenstorrent import get_device

    dev = get_device()
    from tt_bio.sdpa_generic import cb_budget
    print(f"device={dev.id()} arch={dev.arch()} grid={dev.compute_with_storage_grid_size()} cb_budget={cb_budget(dev.arch() == ttnn.Arch.WORMHOLE_B0)}")
    print(f"aiclk_start: {_sample_aiclk()}")

    g = torch.Generator().manual_seed(123)
    nb, c = 30, 384
    min_d, max_d = 0.1, 3.0
    edges_f32 = torch.linspace(min_d, max_d, nb - 1, dtype=torch.float32)
    thresh_u32 = edges_sq_thresholds(min_d, max_d, nb).reshape(1, 32).contiguous()
    w_dist = (torch.randn(nb, c, generator=g) * 0.1).float().contiguous()
    ln_w = (torch.randn(c, generator=g) * 0.3 + 1.0).float().contiguous()
    ln_w2 = (ln_w.double() ** 2).float()[None, None, :].expand(1, 32, c).contiguous()

    rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    tl = dict(layout=ttnn.TILE_LAYOUT, device=dev)
    wd_tt = ttnn.from_torch(w_dist, dtype=ttnn.float32, **rm)
    ed_tt = ttnn.from_torch(thresh_u32, dtype=ttnn.uint32, **rm)
    w2_tt = ttnn.from_torch(ln_w2, dtype=ttnn.float32, **tl)

    cases = [
        ("tiny_f32_unmasked", 1, 32, 32, 16, False, ttnn.float32, 1e-4, 5e-5),
        ("tiny_bf16_unmasked", 1, 32, 32, 66, False, ttnn.bfloat16, 5e-2, 5e-3),
        ("tiny_bfp8_unmasked", 1, 32, 32, 66, False, ttnn.bfloat8_b, 1e-1, 1.5e-2),
        ("wh336_bfp8_masked", 4, 352, 336, 66, True, ttnn.bfloat8_b, 1e-1, 1.5e-2),
        ("bh512_bfp8_unmasked", 1, 512, 512, 66, False, ttnn.bfloat8_b, 1e-1, 1.5e-2),
    ]
    if args.quick:
        cases = cases[:4]

    for name, b, n, n_valid, up, has_mask, odt, max_abs_bar, rel_bar in cases:
        pal = (torch.randn(up, c, generator=g) * 0.1).float().contiguous()
        sid = torch.randint(0, up, (1, n, n), generator=g).to(torch.int32).contiguous()
        coords = (torch.randn(b, n, 3, generator=g) * 0.8).float().contiguous()
        gamma = (torch.randn(b, c, generator=g) * 0.3 + 1.0).float().contiguous()
        beta = (torch.randn(b, c, generator=g) * 0.1).float().contiguous()
        mask = torch.zeros(b, n, dtype=torch.int32)
        mask[:, :n_valid] = 1
        wg = (ln_w.double() * gamma.double()).float()

        pal_tt = ttnn.from_torch(pal, dtype=ttnn.float32, **rm)
        sid_tt = ttnn.from_torch(sid.reshape(n, n), dtype=ttnn.uint32, **rm)
        c4 = torch.nn.functional.pad(coords, [0, 1]).reshape(b, n * 4).contiguous()
        co_tt = ttnn.from_torch(c4, dtype=ttnn.float32, **rm)
        mk_tt = ttnn.from_torch(mask.contiguous(), dtype=ttnn.uint32, **rm)
        wg_tt = ttnn.from_torch(wg[:, None, :].expand(b, 32, c).contiguous(), dtype=ttnn.float32, **tl)
        bt_tt = ttnn.from_torch(beta[:, None, :].expand(b, 32, c).contiguous(), dtype=ttnn.float32, **tl)

        z_tt = rfd4_pair_init(
            wd_tt, pal_tt, sid_tt, co_tt, ed_tt, w2_tt, wg_tt, bt_tt, mk_tt,
            out_dtype=odt, has_mask=has_mask, eps1=1e-5, eps2=1e-5,
        )
        assert z_tt is not None, f"{name}: rfd4_pair_init declined!"
        z_got = ttnn.to_torch(z_tt).float()
        ttnn.synchronize_device(dev)

        z_ref, _, _ = _ref_z(w_dist, pal, sid, coords, edges_f32, ln_w, gamma, beta, mask if has_mask else None)
        z_ref = z_ref.float()
        rr = _rel_rms(z_got, z_ref)
        ma = float((z_got - z_ref).abs().max().item())
        pad_max = 0.0
        if has_mask and n_valid < n:
            pad_max = float(z_got[:, n_valid:, :, :].abs().max().item()) + float(z_got[:, :, n_valid:, :].abs().max().item())
        print(f"[UNIT] {name:22s} rel_rms={rr:.3e} max_abs={ma:.3e} pad_max={pad_max:.3e} dtype={z_tt.dtype}")
        assert pad_max == 0.0, f"{name}: nonzero padding {pad_max}"
        assert rr <= rel_bar, f"{name}: rel_rms {rr} > {rel_bar}"
        if odt == ttnn.float32:
            assert ma <= max_abs_bar, f"{name}: max_abs {ma} > {max_abs_bar}"

        # Micro-benchmark (warm + 10 iters) vs pair_build + typecast on shapes >= 352.
        if n >= 352:
            for _ in range(3):
                t = rfd4_pair_init(wd_tt, pal_tt, sid_tt, co_tt, ed_tt, w2_tt, wg_tt, bt_tt, mk_tt,
                                   out_dtype=odt, has_mask=has_mask, eps1=1e-5, eps2=1e-5)
                ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(10):
                t = rfd4_pair_init(wd_tt, pal_tt, sid_tt, co_tt, ed_tt, w2_tt, wg_tt, bt_tt, mk_tt,
                                   out_dtype=odt, has_mask=has_mask, eps1=1e-5, eps2=1e-5)
                ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
            ms_new = (time.perf_counter() - t0) * 100.0

            const_tt = ttnn.from_torch(pal[sid.long()].contiguous(), dtype=ttnn.float32, **tl)
            _, bins_ref, sc_ref = _ref_z(w_dist, pal, sid, coords, edges_f32, ln_w, gamma, beta, None)
            bins_tt = ttnn.from_torch(bins_ref.reshape(b * n, n).to(torch.int32).contiguous(), dtype=ttnn.uint32, **rm)
            sc_tt = ttnn.from_torch(sc_ref.reshape(b * n, n).float().contiguous(), dtype=ttnn.float32, **rm)
            m_pair = ((mask[:, :, None] & mask[:, None, :]).float()[..., None]).contiguous()
            mp_tt = ttnn.from_torch(m_pair, dtype=odt, **tl) if has_mask else None
            for _ in range(3):
                z0 = pair_build(const_tt, wd_tt, bins_tt, sc_tt, wg_tt, bt_tt)
                z1 = ttnn.typecast(z0, odt)
                ttnn.deallocate(z0)
                if has_mask:
                    z2 = ttnn.multiply(z1, mp_tt)
                    ttnn.deallocate(z1)
                    z1 = z2
                ttnn.deallocate(z1)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(10):
                z0 = pair_build(const_tt, wd_tt, bins_tt, sc_tt, wg_tt, bt_tt)
                z1 = ttnn.typecast(z0, odt)
                ttnn.deallocate(z0)
                if has_mask:
                    z2 = ttnn.multiply(z1, mp_tt)
                    ttnn.deallocate(z1)
                    z1 = z2
                ttnn.deallocate(z1)
            ttnn.synchronize_device(dev)
            ms_old = (time.perf_counter() - t0) * 100.0
            cpd = 60 // b
            print(f"[BENCH] {name:21s} rfd4_pair_init={ms_new:.3f} ms  pair_build+tc{'+mask' if has_mask else ''}={ms_old:.3f} ms  delta={ms_old - ms_new:.3f} ms/step  ({cpd * (ms_old - ms_new) / 1000.0:.3f} s/d @{cpd} steps/d)")
            for t in (const_tt, bins_tt, sc_tt):
                ttnn.deallocate(t)
            if mp_tt is not None:
                ttnn.deallocate(mp_tt)

        ttnn.deallocate(z_tt)
        for t in (pal_tt, sid_tt, co_tt, mk_tt, wg_tt, bt_tt):
            ttnn.deallocate(t)

    print(f"aiclk_end: {_sample_aiclk()}")
    print("ALL_PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    run_tests(p.parse_args())
