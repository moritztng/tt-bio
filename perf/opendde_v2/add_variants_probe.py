"""Which device bf16 add rounds to nearest-even, and what it costs (perf/opendde_v2, card-bound, ~1 min).

usage: TT_VISIBLE_DEVICES=<card> python perf/opendde_v2/add_variants_probe.py <pf_op_capture dump.pt> [block.op] [tokens]
Same real z + u as add_round_probe.py; every variant is scored against torch RNE (differ, bias_ulp) and timed on a
[1, T, T, 512] bf16 pair (T = tokens, default 512) after a warm call, device-synchronised."""
import sys
import time

import torch

from add_round_probe import report


def main():
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    import tt_bio.tenstorrent as _TT
    cap = torch.load(sys.argv[1], weights_only=False)
    key = sys.argv[2] if len(sys.argv) > 2 else "0.triangle_multiplication_start"
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    r = cap["rec"][key]
    z = r["z_in"].reshape(1, 1, -1, r["z_in"].shape[-1])
    u = (r["z_out"].float() - r["z_in"].float()).to(torch.bfloat16).reshape(z.shape)
    ref = (z.float() + u.float()).to(torch.bfloat16)
    dev = _TT.get_device()
    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt)
    host = lambda t: torch.Tensor(ttnn.to_torch(t)).reshape(z.shape)
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=False)
    f32 = lambda t: ttnn.typecast(t, ttnn.float32)
    variants = {
        "add bf16 (shipped)": lambda a, b: ttnn.add(a, b),
        "add bf16 use_legacy=False": lambda a, b: ttnn.add(a, b, use_legacy=False),
        "add bf16 use_legacy=True": lambda a, b: ttnn.add(a, b, use_legacy=True),
        "add bf16 -> dtype fp32 -> typecast": lambda a, b: ttnn.typecast(ttnn.add(a, b, dtype=ttnn.float32), ttnn.bfloat16),
        "add(fp32 a, bf16 b) -> bf16 out": lambda a, b: ttnn.add(f32(a), b, dtype=ttnn.bfloat16),
        "typecast both, add fp32, typecast": lambda a, b: ttnn.typecast(ttnn.add(f32(a), f32(b)), ttnn.bfloat16),
        "add bf16 fp32-dest ckc": lambda a, b: ttnn.add(a, b, compute_kernel_config=ckc),
        "addcmul(a, b, 1)": lambda a, b: ttnn.addcmul(a, b, ttnn.ones_like(b), value=1.0),
    }
    zd, ud = up(z), up(u)
    zt = up(torch.randn(1, T, T, 512).to(torch.bfloat16))
    ut = up(0.05 * torch.randn(1, T, T, 512).to(torch.bfloat16))
    for name, fn in variants.items():
        try:
            out = host(fn(zd, ud))
        except Exception as e:  # a variant the installed ttnn does not take
            print(f"{name:38s} n/a: {str(e).splitlines()[0][:90]}", flush=True)
            continue
        fn(zt, ut)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(5):
            o = fn(zt, ut)
            ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        ms = (time.perf_counter() - t0) / 5 * 1e3
        print(f"[{ms:7.2f} ms @T={T}] ", end="")
        report(name, out, ref)


if __name__ == "__main__":
    main()
