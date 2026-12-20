"""Synced, warmed, interleaved ABBA op-level benchmark for `opm_fused_chunked` vs unfused OPM core."""
from __future__ import annotations

import time
import torch
import ttnn

from tt_bio import opm_fused as OF, opm_relayout as OR, tenstorrent as T


def _unfused_core(a, b, w, bias, z_in, I, J, c_z, ckc):
    """Exact unfused core sequence from `OuterProductMean` (jd_order=True, non-legacy)."""
    C, D = 32, 32
    S = int(a.padded_shape[2])
    a_flat = ttnn.reshape(a, (I * C, S))
    z = ttnn.matmul(a_flat, b, transpose_b=True, compute_kernel_config=ckc)
    y = OR.opm_relayout(z, I, J)
    ttnn.deallocate(z)
    y2 = ttnn.reshape(y, (I * J, C * D))
    out = ttnn.linear(y2, w, bias=bias, compute_kernel_config=ckc)
    ttnn.deallocate(y)
    out = ttnn.reshape(out, (1, I, J, c_z))
    if z_in is not None:
        out_r = ttnn.add(z_in, out)
        ttnn.deallocate(out)
        out = out_r
    return out


def _time_fn(dev, fn, warm=3, iters=10):
    for _ in range(warm):
        o = fn()
        ttnn.synchronize_device(dev)
        if o is not None:
            ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        o = fn()
        ttnn.synchronize_device(dev)
        if o is not None:
            ttnn.deallocate(o)
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_shape(dev, I, J, S, c_z, fidelity, cfgs, has_resid=True, iters=8):
    g = torch.Generator().manual_seed(7)
    a_h = (torch.randn((I, 32, S), generator=g, dtype=torch.bfloat16) * (0.25 / (S ** 0.5))).to(torch.bfloat16)
    b_h = (torch.randn((J * 32, S), generator=g, dtype=torch.bfloat16) * 0.25).to(torch.bfloat16)
    w_h = (torch.randn((1024, c_z), generator=g, dtype=torch.bfloat16) * 0.05).to(torch.bfloat16)
    bias_h = (torch.randn((c_z,), generator=g, dtype=torch.bfloat16) * 0.05).to(torch.bfloat16)
    bias_rep_h = bias_h.unsqueeze(0).expand(32, c_z).contiguous()
    z_in_h = (torch.randn((1, I, J, c_z), generator=g, dtype=torch.bfloat16) * 0.5).to(torch.bfloat16) if has_resid else None

    to_dev = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                       memory_config=ttnn.DRAM_MEMORY_CONFIG)
    a_d, b_d, w_d = to_dev(a_h), to_dev(b_h), to_dev(w_h)
    bias_d, bias_rep_d = to_dev(bias_h), to_dev(bias_rep_h)
    z_in_d = to_dev(z_in_h) if z_in_h is not None else None

    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=fidelity, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )

    def run_base():
        return _unfused_core(a_d, b_d, w_d, bias_d, z_in_d, I, J, c_z, ckc)

    # ABBA per config
    for cfg in cfgs:
        def run_fused(cfg=cfg):
            return OF.run(a_d, b_d, w_d, bias_rep_d, z_in_d, I, J, c_z,
                          compute_kernel_config=ckc, in_place=False,
                          allow_chunked=True, chunked_cfg=cfg)
        a1 = _time_fn(dev, run_base, warm=2, iters=iters)
        b1 = _time_fn(dev, run_fused, warm=2, iters=iters)
        b2 = _time_fn(dev, run_fused, warm=1, iters=iters)
        a2 = _time_fn(dev, run_base, warm=1, iters=iters)
        ta, tb = 0.5 * (a1 + a2), 0.5 * (b1 + b2)
        ratio = ta / tb
        print(f"I={I} J={J} S={S:4d} cz={c_z:3d} fid={str(fidelity).split('.')[-1]:5s} cfg={cfg}: "
              f"base={ta:6.2f}ms ({a1:.2f}/{a2:.2f}) fused={tb:6.2f}ms ({b1:.2f}/{b2:.2f}) -> {ratio:.3f}x", flush=True)

    for t in (a_d, b_d, w_d, bias_d, bias_rep_d):
        ttnn.deallocate(t)
    if z_in_d is not None:
        ttnn.deallocate(z_in_d)


def main():
    dev = T.get_device()
    # Mol-1 shapes (c_z=448, trunk_hifi2)
    for S in (1024, 2048, 4096, 9952):
        bench_shape(dev, 512, 512, S, 448, ttnn.MathFidelity.HiFi2, [(3, 2, 2), (2, 4, 2), (4, 1, 2)], iters=6)
    # OpenFold3 shapes (c_z=128, HiFi4 and HiFi2)
    for S in (3392, 9952):
        bench_shape(dev, 512, 512, S, 128, ttnn.MathFidelity.HiFi4, [(3, 2, 4), (2, 4, 4)], iters=6)
        bench_shape(dev, 512, 512, S, 128, ttnn.MathFidelity.HiFi2, [(3, 2, 4), (2, 4, 4)], iters=6)


if __name__ == "__main__":
    main()
