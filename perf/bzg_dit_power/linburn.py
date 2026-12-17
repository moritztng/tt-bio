#!/usr/bin/env python3
"""Joules per call of the B=8 token-DiT dense linears at FIXED arithmetic (HiFi4, fp32 dest, no fidelity arm).

bzg-kl-diff5 measured these eight linears at 126-134 W and 1006-1175 MHz while every other op in the diffusion
step holds 1343-1350 MHz. They sit at 78-96 % of their FLOP roof, so the only lever left is fewer joules for the
same math: fewer K-block partial round trips through L1, bigger dest subblocks (dst_full_sync_en), fewer cores
burning at once. Each arm here is the served shape and math with one data-movement knob changed.

Per site, per arm: one call to host (torch.equal vs base: a pure data-movement knob must be bit-exact), then a
`--burn-s` burn (sync every 16) with the 20 Hz board sampler -> ms/call, W, AICLK, mJ/call, and
ms_at_1350 = ms x AICLK / 1350 (cycles). Base is re-burned between every arm (a burn heats the chip, so an arm is
read against its neighbouring base only: state/bzg/KLJOULES.md). Telemetry is read-only sysfs.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_dit_power/linburn.py --out out/lb_c28.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "bzg_power"):
    sys.path.insert(0, str(p))

M = 8 * 512
#: name: (K, N, bias, calls/step, served form). Calls per step from the kl-diff5 burn census.
SITES = {
    "qkv": (768, 3072, True, 24, "grid_l1"),       # token qkv `__call__:15497`
    "trans": (768, 1536, False, 72, "grid_l1"),    # transition 18657/18664/18675 (dit_tl1)
    "cond": (768, 1536, True, 48, "cfg_l1"),       # bundle:19231 sc + get_so:19244 (dit_cond_l1, bw=2)
    "cond_sh": (768, 1536, False, 24, "cfg_dram"),  # bundle:19238 sh; base is kb=2, served is kb=8 (dit_cond_sh8 = arm cfg12x10_bw8)
    "gate": (768, 1024, False, 24, "grid"),        # _gate_proj:15952
}
STEPS, FOLDS = 200, 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--burn-s", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio.runtime import umd_index_to_dev_node
    from opburn import Sampler, summ

    chip = int(os.environ["TT_VISIBLE_DEVICES"].split(",")[0])
    node = umd_index_to_dev_node()[chip]
    S = Sampler(node).start()
    dev = T.get_device()
    sync = lambda: ttnn.synchronize_device(dev)  # noqa: E731
    g = dev.compute_with_storage_grid_size()
    GX, GY = int(g.x), int(g.y)

    def ckc(dfs=False, l1acc=True):
        return ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=l1acc, dst_full_sync_en=dfs)

    def cfg(K, N, gx, gy, bw, dfs):
        mt, kt, nt = M // 32, K // 32, N // 32
        if kt % bw:
            return None
        pm, pn = -(-mt // gy), -(-nt // gx)
        cap = 8 if dfs else 4
        sb = max(((h, w) for h in range(1, cap + 1) for w in range(1, cap + 1)
                  if h * w <= cap and pm % h == 0 and pn % w == 0), key=lambda t: (t[0] * t[1], t[1]))
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=sb[0],
            out_subblock_w=sb[1], per_core_M=pm, per_core_N=pn, transpose_mcast=False), (bw, sb, pm, pn, gx, gy)

    res = dict(chip=chip, node=node, grid=[GX, GY], pmax=S.pmax, burn_s=a.burn_s, sites={})
    torch.manual_seed(0)
    for name in a.sites.split(","):
        K, N, has_b, per_step, form = SITES[name]
        x = ttnn.from_torch(torch.randn(8, 512, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(torch.randn(K, N) / K ** 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = (ttnn.from_torch(torch.randn(N) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
             if has_b else None)
        mc = ttnn.DRAM_MEMORY_CONFIG if form in ("grid", "cfg_dram") else ttnn.L1_MEMORY_CONFIG
        grid_main = T.CORE_GRID_MAIN

        def lin(**kw):
            return lambda: ttnn.linear(x, w, bias=b, memory_config=mc, **kw)

        arms = {}
        if form.startswith("grid"):
            arms["base"] = lin(compute_kernel_config=ckc(), core_grid=grid_main)
            arms["dfs"] = lin(compute_kernel_config=ckc(dfs=True), core_grid=grid_main)
            arms["nol1acc"] = lin(compute_kernel_config=ckc(l1acc=False), core_grid=grid_main)
            for gx, gy in ((8, 8), (10, 8), (6, 10)):
                arms[f"grid{gx}x{gy}"] = lin(compute_kernel_config=ckc(), core_grid=ttnn.CoreGrid(y=gy, x=gx))
        else:
            c0 = cfg(K, N, next(c for c in range(GX, GX // 2, -1) if (N // 32) % c == 0), GY, 2, False)
            arms["base"] = lin(compute_kernel_config=ckc(), program_config=c0[0])
        nt = N // 32
        gxu = next(c for c in range(GX, GX // 2, -1) if nt % c == 0)
        for gx, gy in ((gxu, GY), (8, 8)):
            for bw in (4, 6, 8, 12):
                for dfs in (False, True):
                    c = cfg(K, N, gx, gy, bw, dfs)
                    if c is not None:
                        arms[f"cfg{gx}x{gy}_bw{bw}{'_dfs' if dfs else ''}"] = lin(
                            compute_kernel_config=ckc(dfs=dfs), program_config=c[0])

        def burn(fn):
            r = fn(); sync(); ttnn.deallocate(r)
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < a.burn_s:
                for _ in range(16):
                    ttnn.deallocate(fn())
                sync(); n += 16
            t1 = time.perf_counter()
            ms = 1e3 * (t1 - t0) / n
            st = summ(S.window(t0 + 0.5, t1), S.pmax)
            if st.get("n"):
                st["mJ_call"] = round(st["W_mean"] * ms, 2)
                st["ms_at_1350"] = round(ms * st["aiclk_mean"] / 1350, 5)
            return dict(ms=round(ms, 5), calls=n, **st)

        r = arms["base"](); ref = ttnn.to_torch(r).float(); ttnn.deallocate(r)
        cell = dict(K=K, N=N, bias=has_b, per_step=per_step, form=form, arms={})
        order = [k for k in arms if k != "base"]
        cell["arms"]["base#0"] = burn(arms["base"])
        for i, arm in enumerate(order):
            try:
                r = arms[arm]()
                o = ttnn.to_torch(r).float(); ttnn.deallocate(r)
                row = burn(arms[arm])
                row["bitexact"] = bool(torch.equal(o, ref))
                row["max_abs"] = round(float((o - ref).abs().max()), 6)
            except Exception as e:  # noqa: BLE001
                row = dict(error=f"{type(e).__name__}: {e}"[:200])
            cell["arms"][arm] = row
            cell["arms"][f"base#{i + 1}"] = burn(arms["base"])
            print(name, arm, json.dumps(row), flush=True)
            res["sites"][name] = cell
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        for t in (x, w) + ((b,) if b is not None else ()):
            ttnn.deallocate(t)
    S.stop()
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
