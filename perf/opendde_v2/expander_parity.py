"""The structural-token expander on the device vs an upstream golden (perf/opendde_v2, card-bound).

usage: python perf/opendde_v2/expander_parity.py <checkpoint> <golden.pt>
The golden is a opendde-v2-ref capture of `structural_token_expander` (kwargs input_feature_dict, s_inputs_res,
s_res, z_res; output_f64 [s_inputs, s, z, aux]) from a real fold. It runs through `StructuralTokenExpander` on the
model OpenDDE builds, under the serving lever set of this arch, with upstream's own structural-token features."""
import sys
import torch


def rel(dev, ref):
    d = dev.double() - ref.double()
    return dict(rel_fro=float(d.norm() / ref.double().norm()), max_abs=float(d.abs().max()),
                ref_absmax=float(ref.abs().max()))


def main():
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    import tt_bio.tenstorrent as _TT
    from tt_bio import opendde as OD
    ckpt, g = sys.argv[1], torch.load(sys.argv[2], weights_only=False, map_location="cpu")
    kw = g["kwargs"]
    ref = g["output_f64"]
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    m = OD.OpenDDE(OD.load_opendde_checkpoint(ckpt), ckc, dev)
    with _TT.levers(m._levers):
        out = m.expander(dict(kw["input_feature_dict"]), kw["s_inputs_res"].float(), kw["s_res"].float(),
                         kw["z_res"].float())
    Ns = ref[1].shape[0]
    host = [torch.Tensor(ttnn.to_torch(t)).float() if isinstance(t, ttnn.Tensor) else t for t in out]
    print("arch", "wh" if _TT.is_wormhole() else "bh", "Ns", Ns, "aux keys",
          sorted(ref[3]) if isinstance(ref[3], dict) else type(ref[3]).__name__)
    for name, d, r in zip(("s_inputs", "s", "z"), host[:3], ref[:3]):
        print(name, rel(d.reshape(r.shape), r))
    bias = host[3]
    if isinstance(ref[3], dict):
        for k, v in ref[3].items():
            if isinstance(v, torch.Tensor) and isinstance(bias, torch.Tensor) and v.numel() == bias.numel():
                print("aux", k, rel(bias.reshape(v.shape), v))


if __name__ == "__main__":
    main()
