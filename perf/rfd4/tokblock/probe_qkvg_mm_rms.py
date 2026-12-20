"""Device parity and micro-benchmark probe for `tok_qkvg_mm_rms` (weight-pinned QKV+G+QK-RMS+head-split).

Compares shipped `linear(qkvg, minimal_matmul) + qkv_qk_rms_heads_packed` against `qkvg_mm_rms_fwd`
at BH 128 b64 (`B=64, N=128, C=768, H=12, D=64`) or WH 336 b4 (`B=4, N=352, C=768, H=12, D=64`).
Checks q, k, v, g against a float64 host reference and times synced warm median latency per call.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import ttnn  # noqa: E402

from tt_bio import tenstorrent as T  # noqa: E402
from tt_bio.rfd4 import qkvg_mm_rms as QR  # noqa: E402
from tt_bio.rfd4 import rope_qkv_fused as RQ  # noqa: E402


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def bench(dev, fn, warm=3, iters=15):
    for _ in range(warm):
        outs = fn()
        for t in outs:
            ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        for t in outs:
            ttnn.deallocate(t)
        ts.append((t1 - t0) * 1e6)
    return statistics.median(ts)


def _read_aiclk_mhz():
    try:
        out = subprocess.check_output(["tt-smi", "-s"], text=True, timeout=5, stderr=subprocess.DEVNULL)
        d = json.loads(out)
        vals = [int(str(x.get("telemetry", {}).get("aiclk", "")).strip())
                for x in d.get("device_info", [])
                if str(x.get("telemetry", {}).get("aiclk", "")).strip().isdigit()]
        return vals or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=("bh", "wh"), default="bh")
    ap.add_argument("--eps", type=float, default=1e-5)
    args = ap.parse_args()

    dev = T.get_device()
    gs = dev.compute_with_storage_grid_size()
    grid = (int(gs.x), int(gs.y))
    if args.preset == "wh":
        B, N, C, H = 4, 352, 768, 12
        base_cfg = (11, 4, 12, 1, 4)
    else:
        B, N, C, H = 64, 128, 768, 12
        base_cfg = (4, 4, 8, 2, 2)
    D = C // H
    print(f"PROBE_QKVG_MM_RMS preset={args.preset} grid={grid} B={B} N={N} C={C} H={H} D={D} aiclk_start={_read_aiclk_mhz()}")

    gen = torch.Generator().manual_seed(7)
    x_h = torch.randn(B, N, C, generator=gen, dtype=torch.bfloat16) * 0.5
    w_h = torch.randn(C, 4 * C, generator=gen, dtype=torch.bfloat16) * 0.05
    b_h = torch.randn(1, 4 * C, generator=gen, dtype=torch.bfloat16) * 0.05
    gq_h = 1.0 + torch.randn(C, generator=gen, dtype=torch.bfloat16) * 0.1
    gk_h = 1.0 + torch.randn(C, generator=gen, dtype=torch.bfloat16) * 0.1

    # float64 reference
    y_ref = x_h.double() @ w_h.double() + b_h.double()
    qr, kr, vr, gr = y_ref.split(C, dim=-1)
    def rms_split(t, g):
        t = t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + args.eps) * g.double()
        return t.view(B, N, H, D).permute(0, 2, 1, 3).contiguous()
    q_ref = rms_split(qr, gq_h)
    k_ref = rms_split(kr, gk_h)
    v_ref = vr.view(B, N, H, D).permute(0, 2, 1, 3).contiguous()
    g_ref = gr.contiguous()

    tx = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tw = ttnn.from_torch(w_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(b_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tgq = ttnn.from_torch(gq_h.reshape(1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tgk = ttnn.from_torch(gk_h.reshape(1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    ckc_f16 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True,
    )
    mm_cfg = ttnn.MinimalMatmulConfig(
        M_block_size=base_cfg[0], K_block_size=base_cfg[1], N_block_size=base_cfg[2],
        subblock_h=base_cfg[3], subblock_w=base_cfg[4],
        compute_with_storage_grid_size=ttnn.CoreCoord(*grid),
    )

    def run_ship():
        qkvg = ttnn.experimental.minimal_matmul(tx, tw, bias_tensor=tb, dtype=ttnn.bfloat16, compute_kernel_config=ckc_f16, config=mm_cfg)
        qh, kh, vh = RQ.qkv_qk_rms_heads_packed(qkvg, tgq, tgk, H, args.eps, packed_chunks=4)
        return (qh, kh, vh, qkvg)

    s_out = run_ship()
    sq, sk, sv, sg = [ttnn.to_torch(t).float() for t in s_out]
    for t in s_out:
        ttnn.deallocate(t)
    sg = sg[..., 3 * C:]
    s_err = (rel(sq, q_ref), rel(sk, k_ref), rel(sv, v_ref), rel(sg, g_ref))
    s_us = bench(dev, run_ship)
    print(f"BASE ship_qkvg+qkv_rms us={s_us:6.1f} rel_f64=({s_err[0]:.4e}, {s_err[1]:.4e}, {s_err[2]:.4e}, {s_err[3]:.4e})")

    ok_any = False
    for mb, nb, fp32_acc in ((1, 2, True), (2, 2, True), (1, 4, False), (2, 4, False), (4, 2, False)):
        def run_cand(mb=mb, nb=nb, fp32_acc=fp32_acc):
            return QR.qkvg_mm_rms_fwd(tx, tw, tb, tgq, tgk, n_heads=H, eps=args.eps, nb=nb, mb=mb, fp32_acc=fp32_acc)
        outs = run_cand()
        if outs is None:
            print(f"CAND mb={mb} nb={nb} fp32={fp32_acc} DECLINED")
            continue
        cq, ck, cv, cg = [ttnn.to_torch(t).float() for t in outs]
        for t in outs:
            ttnn.deallocate(t)
        c_err = (rel(cq, q_ref), rel(ck, k_ref), rel(cv, v_ref), rel(cg, g_ref))
        finite = all(bool(torch.isfinite(z).all()) for z in (cq, ck, cv, cg))
        us = bench(dev, run_cand)
        d_us = us - s_us
        d_ms = d_us * 42 / 1000.0
        ok = finite and all(ce <= 1.5 * se + 1e-3 for ce, se in zip(c_err, s_err))
        ok_any = ok_any or ok
        print(f"CAND mb={mb} nb={nb} fp32={int(fp32_acc)} us={us:6.1f} delta_us={d_us:+7.1f} step_ms={d_ms:+6.2f} "
              f"rel_f64=({c_err[0]:.4e}, {c_err[1]:.4e}, {c_err[2]:.4e}, {c_err[3]:.4e}) "
              f"finite={finite} {'PASS' if ok else 'FAIL'}")

    for t in (tx, tw, tb, tgq, tgk):
        ttnn.deallocate(t)
    print(f"PROBE_QKVG_MM_RMS_DONE {'PASS' if ok_any else 'FAIL'} aiclk_end={_read_aiclk_mhz()}")
    sys.exit(0 if ok_any else 1)


if __name__ == "__main__":
    main()
