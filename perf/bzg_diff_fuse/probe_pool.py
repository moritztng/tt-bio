#!/usr/bin/env python3
"""Ceilings of the two remaining token-DiT fusions at the served B=8 512-token shape, before building either.

AdaLN (lever a): the served pair is `layer_norm -> L1` then `addcmul_at(sh, LN(a), sc)` with sc / sh column windows of
one [8, 512, 1536] tensor. A fused kernel cannot beat `layer_norm` alone by more than the pair's extra, so the
ceiling is `pair - ln_only`, and `addcmul_at` alone is printed beside it.

Transition (lever b): at M = 4096 the B=8 transition runs three 768 -> 1536 linears into L1 (`dit_tl1`) and
`swiglu3_inplace`. One concatenated 768 -> 4608 linear prices the program merge; `swiglu3` alone prices what an
epilogue fusion could remove at most.

Each arm is one trace of `reps` calls, arms replayed interleaved (ABBA), AICLK sampled during by a subprocess.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "bzg_census_ship", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2 as B2
    from tt_bio.addcmul_at import addcmul_at
    from tt_bio import dit_ew_f32 as EW
    from tt_bio.runtime import umd_index_to_dev_node
    from lanes_bubble import SubprocessSampler

    dev = T.get_device()
    B, N, D = a.batch, a.tokens, 768
    L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    torch.manual_seed(0)
    up = lambda t, mc=DR: ttnn.from_torch(t.to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev,  # noqa: E731
                                          dtype=ttnn.bfloat16, memory_config=mc)
    act = up(torch.randn(B, N, D))
    scsh = up(torch.randn(B, N, 2 * D) * 0.5, L1)          # served: the adaLN terms live in L1 (dit_cond_l1)
    w = [up(torch.randn(D, 2 * D) * D ** -0.5) for _ in range(3)]
    w_wide = up(torch.cat([torch.randn(D, 2 * D) * D ** -0.5 for _ in range(3)], dim=1))
    h3 = [up(torch.randn(B, N, 2 * D)) for _ in range(3)]       # DRAM: L1 cannot hold these beside scsh here

    def ln_only():
        o = ttnn.layer_norm(act, epsilon=1e-5, compute_kernel_config=ckc, memory_config=L1)
        ttnn.deallocate(o)

    def addcmul_only(_an=[None]):
        if _an[0] is None:
            _an[0] = ttnn.layer_norm(act, epsilon=1e-5, compute_kernel_config=ckc, memory_config=L1)
        o = addcmul_at(scsh, _an[0], scsh, D, x_off=D, z_off=0, memory_config=L1)
        ttnn.deallocate(o)

    def pair():
        an = ttnn.layer_norm(act, epsilon=1e-5, compute_kernel_config=ckc, memory_config=L1)
        o = addcmul_at(scsh, an, scsh, D, x_off=D, z_off=0, memory_config=L1)
        ttnn.deallocate(an)
        ttnn.deallocate(o)

    def lin3():
        for wi in w:
            o = ttnn.linear(act, wi, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=L1)
            ttnn.deallocate(o)

    def lin_wide():
        o = ttnn.linear(act, w_wide, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=DR)
        ttnn.deallocate(o)

    def lin3_dram():
        for wi in w:
            o = ttnn.linear(act, wi, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=DR)
            ttnn.deallocate(o)

    def swiglu3():
        assert EW.swiglu3_inplace(h3[0], h3[1], h3[2]) is not None, "swiglu3 declined"

    arms = dict(ln_only=ln_only, addcmul_only=addcmul_only, pair=pair, lin3=lin3, lin3_dram=lin3_dram,
                lin_wide=lin_wide, swiglu3=swiglu3)
    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"), shape=dict(B=B, N=N, D=D),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    traces, errors = {}, {}
    with T.lever_scope(B2.BH_LEVERS_NORMAL):
        for name, fn in arms.items():
            try:
                fn(); fn(); ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(a.reps):
                    fn()
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.synchronize_device(dev)
                traces[name] = tid
            except Exception as e:
                errors[name] = f"{type(e).__name__}: {str(e)[:300]}"
            print("ARM", name, errors.get(name, "ok"), flush=True)
    out["errors"] = errors
    names = list(traces)
    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    clk = SubprocessSampler(umd_index_to_dev_node()[chip], hz=20.0)
    clk.start()
    legs = []
    try:
        for r in range(a.rounds):
            for name in (names if r % 2 == 0 else names[::-1]):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, traces[name], cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                legs.append((name, 1e3 * (time.perf_counter() - t0) / a.reps))
    finally:
        clk.stop()
    for tid in traces.values():
        ttnn.release_trace(dev, tid)
    mhz = sorted(r[1] for r in clk.rows)
    out["clock"] = (dict(n=len(mhz), aiclk_med=mhz[len(mhz) // 2], aiclk_min=mhz[0], aiclk_max=mhz[-1])
                    if mhz else "NOT SAMPLED")
    med = {n: statistics.median(ms for nm, ms in legs if nm == n) for n in names}
    out["ms_per_call"] = {n: round(v, 4) for n, v in med.items()}
    per_fold = lambda ms, calls: round(calls * 200 * ms / B / 1e3, 4)  # noqa: E731
    ceil = {}
    if {"pair", "ln_only"} <= set(med):
        ceil["adaln_fuse_token_48"] = per_fold(med["pair"] - med["ln_only"], 48)
    if {"lin3", "lin_wide"} <= set(med):
        ceil["transition_merge_24"] = per_fold(med["lin3"] - med["lin_wide"], 24)
    if "swiglu3" in med:
        ceil["swiglu_epilogue_24"] = per_fold(med["swiglu3"], 24)
    out["ceiling_s_per_fold"] = ceil
    out["legs"] = [[n, round(ms, 4)] for n, ms in legs]
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print("TIMING", json.dumps({k: out[k] for k in ("ms_per_call", "ceiling_s_per_fold", "clock")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
