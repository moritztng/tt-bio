"""Does the device round bf16 results to nearest-even? (perf/opendde_v2, card-bound, seconds)

usage: TT_VISIBLE_DEVICES=<card> python perf/opendde_v2/add_round_probe.py <pf_op_capture dump.pt> [block.op]
Takes a real trunk z (bf16) and that op's real update from the capture, and forms z + u on the device several ways.
Each result is compared with torch's round-to-nearest-even of the exact fp32 result:
  differ   fraction of elements that differ from RNE
  bias_ulp mean of sign(ref) * (dev - ref) / ulp(ref): > 0 = rounds away from zero, < 0 = toward zero, RNE ~ 0
  zdrift   <dev - ref, ref> / |ref|^2 x 1e4 (the per-op drift pf_op_error reads)"""
import sys

import torch


def ulp(t):
    """bf16 unit in the last place of each element."""
    e = torch.frexp(t.float())[1]
    return torch.ldexp(torch.ones_like(t, dtype=torch.float32), (e - 8).to(torch.int32))


def report(name, dev, ref):
    dev, ref = dev.double(), ref.double()
    nz = ref != 0
    d = (dev - ref)[nz]
    print(f"{name:34s} differ {(d != 0).double().mean().item():.5f}  bias_ulp "
          f"{(torch.sign(ref[nz]) * d / ulp(ref[nz]).double()).mean().item():+.5f}  zdrift "
          f"{1e4 * ((dev - ref) * ref).sum().item() / (ref * ref).sum().item():+.4f}", flush=True)


def main():
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    import tt_bio.tenstorrent as _TT
    cap = torch.load(sys.argv[1], weights_only=False)
    key = sys.argv[2] if len(sys.argv) > 2 else "24.transition_z"
    r = cap["rec"][key]
    z = r["z_in"].reshape(1, 1, -1, r["z_in"].shape[-1])          # bf16
    u = (r["z_out"].float() - r["z_in"].float()).to(torch.bfloat16).reshape(z.shape)
    exact = z.float() + u.float()                                  # fp32 sum of two bf16 values (exact or nearly)
    ref = exact.to(torch.bfloat16)                                 # RNE
    dev = _TT.get_device()
    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt)
    host = lambda t: torch.Tensor(ttnn.to_torch(t)).reshape(z.shape)
    print("key", key, "elements", z.numel(), "host RNE self-check:", flush=True)
    report("torch exact->bf16 (RNE)", ref, ref)
    report("torch truncation", (exact.view(torch.int32) & ~0xFFFF).view(torch.float32), ref)
    zd, ud = up(z), up(u)
    report("ttnn.add bf16", host(ttnn.add(zd, ud)), ref)
    report("ttnn.add_ bf16 in place", host(ttnn.add_(up(z), ud)), ref)
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    report("ttnn.add fp32 in -> typecast bf16",
           host(ttnn.typecast(ttnn.add(ttnn.typecast(zd, ttnn.float32), ttnn.typecast(ud, ttnn.float32)),
                              ttnn.bfloat16)), ref)
    report("typecast(exact fp32) -> bf16", host(ttnn.typecast(up(exact, ttnn.float32), ttnn.bfloat16)), ref)
    report("from_torch(exact fp32, bf16)", host(up(exact)), ref)
    # A matmul whose fp32 result must be packed to bf16: z rows times identity-plus-small, output bf16 vs fp32.
    C = z.shape[-1]
    w = (torch.eye(C) + 0.01 * torch.randn(C, C, generator=torch.Generator().manual_seed(0))).to(torch.bfloat16)
    x = z[..., :4096, :]
    mm32 = torch.Tensor(ttnn.to_torch(ttnn.matmul(up(x), up(w), dtype=ttnn.float32, compute_kernel_config=ckc)))
    mm16 = torch.Tensor(ttnn.to_torch(ttnn.matmul(up(x), up(w), dtype=ttnn.bfloat16, compute_kernel_config=ckc)))
    report("matmul fp32 dest -> bf16 pack", mm16, mm32.to(torch.bfloat16))


if __name__ == "__main__":
    main()
