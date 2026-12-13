"""The confidence head on the device vs an upstream golden (perf/opendde_v2, card-bound).

usage: python perf/opendde_v2/conf_parity.py <checkpoint> <golden.pt>
The golden is a opendde-v2-ref capture of `confidence_head` (kwargs input_feature_dict, s_inputs, s_trunk, z_trunk,
x_pred_coords [M, N_atom, 3]; output [plddt, pae, pde, resolved] logits, CPU fp32). It runs through the fold's own
path (`z_base_host` -> `z_base_upload` -> `confidence_device_samples`, keep_logits) on a ConfidenceHead built the way
OpenDDE builds it, under the serving lever set of this arch. Logits are compared per head, and the user-facing numbers
(mean pLDDT, pTM, ipTM) against the same post-processing applied to the golden's logits."""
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
    from tt_bio import protenix as PX
    ckpt, gold = sys.argv[1], torch.load(sys.argv[2], weights_only=False, map_location="cpu")
    sd = OD.load_opendde_checkpoint(ckpt)
    shared = OD.route_opendde_weights(sd)["shared"]
    P = "confidence_head."
    kw = gold["kwargs"]
    feats = dict(kw["input_feature_dict"])
    s_inputs, s_trunk, z_trunk = (kw[k].float() for k in ("s_inputs", "s_trunk", "z_trunk"))
    coords = kw["x_pred_coords"].float()
    g_plddt, g_pae, g_pde = (t.float() for t in gold["output"][:3])
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    levers = OD.NORMAL_LEVERS if _TT.is_wormhole() else OD.BH_NORMAL_LEVERS
    with _TT.levers(_TT.model_levers(levers, levers, spec=None)):
        ch = PX.ConfidenceHead({k[len(P):]: v for k, v in shared.items() if k.startswith(P)}, dev, ckc,
                               gated_move=True, softmax_scope="opendde")
        zb = ch.z_base_upload(ch.z_base_host(s_inputs, z_trunk))
        try:
            confs = ch.confidence_device_samples(s_inputs, s_trunk, zb, list(coords), feats, keep_logits=True)
        finally:
            ch.drop_device_resident()
    print("arch", "wh" if _TT.is_wormhole() else "bh", "N", s_trunk.shape[0], "samples", len(confs), "c_z", z_trunk.shape[-1])
    for i, c in enumerate(confs):
        ref = ch._postprocess(g_pae[i], g_pde[i], g_plddt[i], feats)
        print(f"sample {i} plddt_logits", rel(c["plddt_logits"], g_plddt[i]), "pae_logits", rel(c["pae_logits"], g_pae[i]),
              "pde_logits", rel(c["pde_logits"], g_pde[i]))
        print(f"sample {i} plddt {c['plddt']:.4f} ref {float(ref['plddt']):.4f}  ptm {float(c['ptm']):.4f} ref "
              f"{float(ref['ptm']):.4f}  iptm {float(c['iptm']):.4f} ref {float(ref['iptm']):.4f}")


if __name__ == "__main__":
    main()
