"""The 24-block token DiT on the device vs an upstream float64 golden (perf/opendde_v2, card-bound).

usage: python perf/opendde_v2/dit_parity.py <checkpoint> <golden.pt> [fp32]
The golden is a opendde-v2-ref capture of `diffusion_module.diffusion_transformer` (kwargs a [M, N, 768],
s [M, N, c_s], z = LN(pair_z) channel-first [c_z, N, N], extra_attn_bias [N, N]; output_f64 a).
It runs through the model's own per-fold bias path (_dit_z_device, _dit_block_biases) and _token_dit_device,
on a DiffusionModule built the way OpenDDE builds it (bf16 diffusion; `fp32` lifts the pin), under the serving lever set of this arch.
_dit_z_device layer-norms its input again; LN is idempotent to fp32 eps, so passing LN(pair_z) is exact."""
import sys
import torch


def rel(dev, ref):
    d = dev.double() - ref
    return dict(rel_fro=float(d.norm() / ref.norm()), max_abs=float(d.abs().max()),
                rel_max=float(d.abs().max() / ref.abs().mean()))


def main():
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    import tt_bio.tenstorrent as _TT
    from tt_bio import opendde as OD
    from tt_bio import protenix as PX
    ckpt, gold = sys.argv[1], torch.load(sys.argv[2], weights_only=False, map_location="cpu")
    sd = OD.load_opendde_checkpoint(ckpt)
    shared = OD.route_opendde_weights(sd)["shared"]
    P = "diffusion_module."
    kw = gold["kwargs"]
    a, s = kw["a"].float(), kw["s"].float()
    zp = kw["z"].float().permute(1, 2, 0).contiguous()
    M, N = a.shape[0], a.shape[1]
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    levers = OD.NORMAL_LEVERS if _TT.is_wormhole() else OD.BH_NORMAL_LEVERS
    with _TT.levers(_TT.model_levers(levers, levers, spec=None)):
        dm = PX.DiffusionModule({k[len(P):]: v for k, v in shared.items() if k.startswith(P)}, dev, ckc,
                                diffusion_fp32=sys.argv[3:4] == ["fp32"])
        biases = dm._dit_block_biases(dm._dit_z_device(zp), kw.get("extra_attn_bias"))
        out = dm._token_dit_device(dm._up_dit(a), dm._up_dit(s), biases, N)
    o = torch.Tensor(ttnn.to_torch(out)).reshape(M, N, -1)
    print("arch", "wh" if _TT.is_wormhole() else "bh", "dit blocks", dm.DIT_BLOCKS, "M", M, "N", N, "dtype", dm._dit_dtype)
    print("a", rel(o, gold["output_f64"]))


if __name__ == "__main__":
    main()
