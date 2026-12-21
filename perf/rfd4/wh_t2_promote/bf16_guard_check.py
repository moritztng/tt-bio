"""Verify on Wormhole that promoted defaults do not regress `bf16 z` `trimul_t2pk`."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import ttnn

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

from tt_bio import mm_generic as MG  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402
from tt_bio import trimul_tail as TT  # noqa: E402
from tt_bio.rfd4 import trunk as TR  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.pop("TT_BIO_LEVERS", None)
    assert T.is_wormhole(), "bf16_guard_check is Wormhole-only"
    levers = TR.mode_levers(training=False)
    for k in ("t2_ln_nogb", "t2_retile_batch", "t2_sbw4"):
        assert k in levers, f"missing {k} in WH defaults"
    assert "t2_lofi" not in levers

    B, S, K, N = 4, 352, 256, 384
    dev = T.get_device()
    try:
        TT.set_t2(True)
        ckc = MG.ckc_args(T.trunk_compute_kernel_config(TR.compute_kernel_config()))
        grid = tuple(T.COMPUTE_GRID_MAIN)
        gen = torch.Generator().manual_seed(S * 31 + B)
        xh = (torch.randn(B, S, S, K, generator=gen) * 2.0 + torch.randn(B, S, S, 1, generator=gen)).to(torch.bfloat16)
        xcmh = xh.permute(0, 3, 1, 2).contiguous()
        gh = torch.randn(B, S, S, N, generator=gen, dtype=torch.bfloat16)
        zh = torch.randn(B, S, S, N, generator=gen, dtype=torch.bfloat16)
        wh = (torch.randn(K, N, generator=gen) / (K ** 0.5)).to(torch.bfloat16)
        gamh = (1.1 + 0.35 * torch.randn(1, K, generator=gen)).clamp(0.31, 2.14).to(torch.bfloat16)
        beth = torch.zeros(1, K, dtype=torch.bfloat16)
        wp_nogb_h = TT.t2_host_weights(wh, gamh)

        def up(t, dt=ttnn.bfloat16):
            return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

        ln_wt = up(gamh, ttnn.bfloat16)
        ln_bt = up(beth, ttnn.bfloat16)
        wpt = up(wh, ttnn.bfloat16)
        wp_nogb_t = up(wp_nogb_h, wpt.dtype)
        xt = ttnn.allocate_tensor_on_device(ttnn.Shape([B, S, S, K]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT,
                                            dev, ttnn.DRAM_MEMORY_CONFIG)
        xcmt = up(xcmh, ttnn.bfloat8_b)
        gt = up(gh, ttnn.bfloat8_b)
        zt16 = up(zh, ttnn.bfloat16)
        zt8 = up(zh, ttnn.bfloat8_b)

        with T.lever_scope(levers):
            guard_bf16 = TT.t2_nogb_enabled(zt16)
            guard_bfp8 = TT.t2_nogb_enabled(zt8)
        assert guard_bf16 is False, f"expected False for bf16 z, got {guard_bf16}"
        assert guard_bfp8 is True, f"expected True for bfp8 z, got {guard_bfp8}"

        built = {}
        orig_build = TT._build_t2

        def _cap(*a, **k):
            built["last"] = {
                "mb": int(a[8][0]),
                "sbw": int(a[8][4]),
                "ln_batch": bool(k.get("ln_batch", False)),
                "ln_fused": int(k.get("ln_fused", 0)),
                "retile_batch": bool(k.get("retile_batch", False)),
                "no_gb": bool(k.get("no_gb", False)),
                "mm_fid": str(TT.t2_mm_fid(K // 32, N // 32, False)),
                "z_dtype": str(a[5].dtype),
            }
            return orig_build(*a, **k)

        TT._build_t2 = _cap

        def run_arm(z_t, arm_levers, forced_no_gb=None, forced_retile=0, forced_sbw=None):
            TT.T2PK = True
            TT.T2PK_MB = 2
            TT.T2PK_IN = 2
            TT.T2_LN_NO_GB = 0
            TT.T2_RETILE_BATCH = forced_retile
            TT.T2_SBW = forced_sbw
            TT.T2_LOFI_WH = False
            with T.lever_scope(arm_levers):
                ng = TT.t2_nogb_enabled(z_t) if forced_no_gb is None else bool(forced_no_gb)
                w = wp_nogb_t if ng else wpt
                out = TT.fused_tail_ln(xt, ln_wt, ln_bt, w, gt, z_t, ckc, grid,
                                       stream16=True, xcm=xcmt, no_gb=ng)
            assert out is not None, f"T2 declined ({dict(TT.T2PK_WHY)} {dict(TT.REJECTS)})"
            return out

        def timed(fn, warm=3, n=9):
            for _ in range(warm):
                fn()
            ttnn.synchronize_device(dev)
            xs = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                ttnn.synchronize_device(dev)
                xs.append((time.perf_counter() - t0) * 1000.0)
            return round(statistics.median(xs), 4)

        base_levers = levers - TR.WH_T2_LEVERS
        arms = [
            ("bf16_base", zt16, base_levers, False, 0, None),
            ("bf16_cand_guarded", zt16, levers, None, 0, None),
            ("bf16_retile_only", zt16, base_levers, False, 1, None),
            ("bf16_sbw4_only", zt16, base_levers, False, 0, 4),
            ("bfp8_base", zt8, base_levers, False, 0, None),
            ("bfp8_cand", zt8, levers, None, 0, None),
        ]
        cfgs = {}
        res = {name: [] for name, *_ in arms}
        for r in range(3):
            order = arms if r % 2 == 0 else list(reversed(arms))
            for name, z_t, lvs, ng, fr, fs in order:
                built.pop("last", None)
                if r == 0:
                    z_chk = up(zh, z_t.dtype)
                    run_arm(z_chk, lvs, ng, fr, fs)
                    ttnn.synchronize_device(dev)
                    assert bool(torch.isfinite(ttnn.to_torch(z_chk).float()).all()), f"non-finite output in {name}"
                    ttnn.deallocate(z_chk)
                ms = timed(lambda z=z_t, lv=lvs, fng=ng, frt=fr, fsb=fs: run_arm(z, lv, fng, frt, fsb))
                if r == 0:
                    cfgs[name] = built.get("last")
                res[name].append(ms)

        med = {k: round(statistics.median(v), 4) for k, v in res.items()}
        out = {
            "ok": True,
            "guard_bf16": guard_bf16,
            "guard_bfp8": guard_bfp8,
            "med_ms": med,
            "bf16_delta_ms": round(med["bf16_cand_guarded"] - med["bf16_base"], 4),
            "bf16_retile_delta_ms": round(med["bf16_retile_only"] - med["bf16_base"], 4),
            "bf16_sbw4_delta_ms": round(med["bf16_sbw4_only"] - med["bf16_base"], 4),
            "bfp8_delta_ms": round(med["bfp8_cand"] - med["bfp8_base"], 4),
            "all_ms": res,
            "cfgs": cfgs,
        }
        Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(json.dumps(out, indent=2, sort_keys=True))
        assert cfgs["bf16_cand_guarded"]["no_gb"] is False
        assert cfgs["bf16_cand_guarded"]["retile_batch"] is False
        assert cfgs["bf16_cand_guarded"]["sbw"] == 1
        assert cfgs["bf16_cand_guarded"]["ln_fused"] == 3
        assert cfgs["bf16_cand_guarded"]["mm_fid"] == "None"
        assert cfgs["bfp8_cand"]["no_gb"] is True
        assert cfgs["bfp8_cand"]["ln_fused"] == 1
        assert cfgs["bfp8_cand"]["retile_batch"] is True
        assert cfgs["bfp8_cand"]["sbw"] == 4
        assert cfgs["bfp8_cand"]["mm_fid"] == "None"
        assert out["bf16_delta_ms"] <= 0.15, f"bf16 regression leaked: {out['bf16_delta_ms']}"
        return 0
    finally:
        T.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
