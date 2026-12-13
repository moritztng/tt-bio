"""Diffusion pair conditioning on the device vs an upstream golden (perf/opendde_v2, card-bound).

usage: python perf/opendde_v2/paircond_parity.py <checkpoint> <refiner_golden.pt> <conditioning_golden.pt>
Upstream compresses the refined structural pair (layernorm_z_trunk + linear_no_bias_z_trunk) and then conditions it
(concat relpe, LN, linear_no_bias_z, two transitions). The input is the opendde-v2-ref capture of
`structural_token_refiner` (output z [Ns, Ns, c_z]) and the reference is the same fold's capture of
`diffusion_module.diffusion_conditioning` (args t, relp [Ns, Ns, 139]; output pair [Ns, Ns, c_z_pair]). Both stages
run through `Protenix._diffusion_pair_cond` on the model OpenDDE builds, under the serving lever set of this arch."""
import sys
import torch


def rel(dev, ref):
    d = dev.double() - ref.double()
    return dict(rel_fro=float(d.norm() / ref.double().norm()), max_abs=float(d.abs().max()))


def main():
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    import tt_bio.tenstorrent as _TT
    from tt_bio import opendde as OD
    ckpt = sys.argv[1]
    ref_g, cond_g = (torch.load(p, weights_only=False, map_location="cpu") for p in sys.argv[2:4])
    out = ref_g["output_f64"] if ref_g.get("output_f64") is not None else ref_g["output"]
    z = (out[1] if isinstance(out, (list, tuple)) else out).float()
    relp = cond_g["args"][1].float()
    ref = cond_g["output_f64"][1] if cond_g.get("output_f64") is not None else cond_g["output"][1]
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    m = OD.OpenDDE(OD.load_opendde_checkpoint(ckpt), ckc, dev)
    P = m._protenix
    with _TT.levers(m._levers):
        pz = P._diffusion_pair_cond(_TT.upload(z.unsqueeze(0), ttnn.bfloat16, dev), relp, device=False)
    pz = (torch.Tensor(ttnn.to_torch(pz)) if isinstance(pz, ttnn.Tensor) else pz).float()
    Ns = z.shape[0]
    pz = pz.reshape(Ns, Ns, -1)
    print("arch", "wh" if _TT.is_wormhole() else "bh", "Ns", Ns, "c_z", z.shape[-1], "c_z_pair", pz.shape[-1],
          "dtype", P.diffusion.dtype)
    print("pair_z", rel(pz, ref))


if __name__ == "__main__":
    main()
