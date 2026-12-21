"""Verify WH `t2_sig_lut2` parity + timing on both `bfp8 z` and `bf16 z` (and extreme sigmoid inputs)."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
from tt_bio import mm_generic as MG, tenstorrent as T, trimul_tail as TT  # noqa: E402
from tt_bio.rfd4.trunk import WH_NORMAL_LEVERS, compute_kernel_config  # noqa: E402


def main():
    dev = T.get_device()
    try:
        ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
        grid = tuple(T.COMPUTE_GRID_MAIN)
        B, n, K, N = 4, 352, 256, 384
        kt, nt = K // 32, N // 32

        def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def timed(f, warm=3, reps=15):
            for _ in range(warm):
                f()
            ttnn.synchronize_device(dev)
            ms = []
            for _ in range(reps):
                t0 = time.perf_counter()
                f()
                ttnn.synchronize_device(dev)
                ms.append((time.perf_counter() - t0) * 1e3)
            return round(statistics.median(ms), 4)

        gen = torch.Generator().manual_seed(n * 31 + B)
        x = (torch.randn(B, n, n, K, generator=gen) * 2.0 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
        zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
        # Mix normal + extreme gate values ([-12, 12]) to test saturation and zero continuity.
        gh = (torch.randn(B, n, n, N, generator=gen) * 2.5).clamp(-12.0, 12.0).to(torch.bfloat16)
        wh = (torch.randn(K, N, generator=gen) / (K ** 0.5)).to(torch.bfloat16)
        gamh = (1.1 + 0.35 * torch.randn(1, K, generator=gen)).clamp(0.31, 2.14).to(torch.bfloat16)
        beth = torch.zeros(1, K, dtype=torch.bfloat16)

        x64 = x.to(torch.float64)
        mu64 = x64.mean(dim=-1, keepdim=True)
        var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
        xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64)
        ref64 = zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))
        upd_ref64 = ref64 - zh.to(torch.float64)

        xcm = up(x.permute(0, 3, 1, 2), ttnn.bfloat8_b)
        xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev,
                                            ttnn.DRAM_MEMORY_CONFIG)
        g = up(gh, ttnn.bfloat8_b)
        w_nogb = up(TT.t2_host_weights(wh, gamh), ttnn.bfloat16)
        w_gb = up(wh, ttnn.bfloat16)
        gamma, beta = up(gamh), up(beth)

        base_levers = WH_NORMAL_LEVERS
        cand_levers = WH_NORMAL_LEVERS | frozenset({"t2_sig_lut2"})

        def run_arm(z_t, levers):
            with T.lever_scope(levers):
                TT.set_t2(True)
                TT.T2PK = True
                ng = TT.t2_nogb_enabled(z_t)
                return TT.fused_tail_ln(xo, gamma, beta, w_nogb if ng else w_gb, g, z_t, ckc, grid,
                                        stream16=True, xcm=xcm, no_gb=ng)

        zt8 = up(zh, ttnn.bfloat8_b)
        zt16 = up(zh, ttnn.bfloat16)
        arms = [
            ("bfp8_base", zt8, base_levers),
            ("bfp8_lut2", zt8, cand_levers),
            ("bf16_base", zt16, base_levers),
            ("bf16_lut2", zt16, cand_levers),
        ]
        parity = {}
        for name, z_t, lvs in arms:
            z_chk = up(zh, z_t.dtype)
            with T.lever_scope(lvs):
                sp = int(TT._sigpoly(True, t2=True, resid=z_chk))
                ng = bool(TT.t2_nogb_enabled(z_chk))
            r = run_arm(z_chk, lvs)
            assert r is not None, f"{name} declined"
            ttnn.synchronize_device(dev)
            ht = ttnn.to_torch(z_chk).float()
            assert bool(torch.isfinite(ht).all()), f"non-finite output in {name}"
            err64 = (ht.double() - ref64).pow(2).mean().sqrt().item() / ref64.pow(2).mean().sqrt().item()
            upd_err64 = ((ht.double() - zh.to(torch.float64)) - upd_ref64).pow(2).mean().sqrt().item() / upd_ref64.pow(2).mean().sqrt().item()
            parity[name] = {
                "finite": True,
                "sigpoly": sp,
                "no_gb": ng,
                "rel_rms_fp64": round(err64, 6),
                "upd_rel_rms_fp64": round(upd_err64, 6),
            }
            ttnn.deallocate(z_chk)

        res = {name: [] for name, *_ in arms}
        for r in range(3):
            order = arms if r % 2 == 0 else list(reversed(arms))
            for name, z_t, lvs in order:
                res[name].append(timed(lambda z=z_t, lv=lvs: run_arm(z, lv)))

        med = {k: round(statistics.median(v), 4) for k, v in res.items()}
        out = {
            "ok": True,
            "parity": parity,
            "med_ms": med,
            "bfp8_delta_ms": round(med["bfp8_lut2"] - med["bfp8_base"], 4),
            "bf16_delta_ms": round(med["bf16_lut2"] - med["bf16_base"], 4),
            "all_ms": res,
        }
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        Path(A.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(json.dumps(out, indent=2, sort_keys=True), flush=True)
        assert parity["bfp8_base"]["sigpoly"] == 2 and parity["bfp8_lut2"]["sigpoly"] == 3
        assert parity["bf16_base"]["sigpoly"] == 2 and parity["bf16_lut2"]["sigpoly"] == 2
        assert parity["bf16_base"]["no_gb"] is False and parity["bf16_lut2"]["no_gb"] is False
        assert parity["bfp8_base"]["no_gb"] is True and parity["bfp8_lut2"]["no_gb"] is True
        return 0
    finally:
        T.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
