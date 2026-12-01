"""One MSA module block on the device vs an upstream float64 golden (perf/opendde_v2, card-bound).

usage: python perf/opendde_v2/msa_block_parity.py <checkpoint> <golden.pt>
The golden is a opendde-v2-ref capture of `MSABlock` (args m [D, N, c_m], z [N, N, c_z]; output_f64 [m, z]).
The block runs through the trunk's own `_msa` on a Trunk built the way the model builds it, at the token
bucket with the trunk's pad masks and poison padding, under the serving lever set of this arch. Only z is
compared: `_msa` returns z, and with OpenDDE's update-first order z already reads the updated m through OPM."""
import sys
import torch
import torch.nn.functional as F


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
    from tt_bio.token_axis import token_pad_masks_torch
    ckpt, gold = sys.argv[1], torch.load(sys.argv[2], weights_only=False, map_location="cpu")
    sd = OD.load_opendde_checkpoint(ckpt)
    C = OD.opendde_config(sd)
    blk = int(gold["module"].rsplit(".", 1)[1])
    m, z = (a.float() for a in gold["args"])
    D, N = m.shape[0], m.shape[1]
    Np = PX.bucketed_width(N, None)
    pad = Np - N
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    levers = OD.NORMAL_LEVERS if _TT.is_wormhole() else OD.BH_NORMAL_LEVERS
    with _TT.levers(_TT.model_levers(levers, levers, spec=None)):
        trunk = PX.Trunk(OD.route_opendde_weights(sd)["shared"], _TT.trunk_compute_kernel_config(ckc),
                         c_z=C["c_z"], msa_update_first=True, gated_move=True, softmax_scope="opendde")
        trunk.MSA = [trunk.MSA[blk]]
        pmask = attn = None
        if pad:
            q = PX._pad_poison()
            m = F.pad(m, (0, 0, 0, pad), value=q)
            z = F.pad(z, (0, 0, 0, pad, 0, pad), value=q)
            _, pm, at = token_pad_masks_torch(N, Np)
            pmask, attn = trunk._up(pm), trunk._up(at)
        z_out = trunk._msa(trunk._up(z.reshape(1, Np, Np, -1)), trunk._up(m.reshape(1, D, Np, -1)), pmask, attn)
    z_h = torch.Tensor(ttnn.to_torch(z_out)).reshape(Np, Np, -1)[:N, :N]
    print("arch", "wh" if _TT.is_wormhole() else "bh", "block", gold["module"], "D", D, "N", N, "Np", Np,
          "c_z", C["c_z"])
    print("z", rel(z_h, gold["output_f64"][1]))


if __name__ == "__main__":
    main()
