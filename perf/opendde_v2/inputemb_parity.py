"""The input embedder (atom attention encoder -> s_inputs) on the device vs an upstream golden (perf/opendde_v2, card-bound).

usage: python perf/opendde_v2/inputemb_parity.py <checkpoint> <golden.pt>
The golden is a opendde-v2-ref capture of `input_embedder` (args [input_feature_dict]; output_f64 s_inputs [N, 449]).
It runs the fold's own first stage (`_atom_feat_inputs` + `input_aae`, as `_trunk_stage` calls them) on the model
OpenDDE builds, under the serving lever set of this arch, with upstream's own features (its rotated ref_pos too)."""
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
    feats = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
             for k, v in g["args"][0].items()}
    ref = g["output_f64"] if g.get("output_f64") is not None else g["output"]
    ref = ref[0] if isinstance(ref, (list, tuple)) else ref
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    m = OD.OpenDDE(OD.load_opendde_checkpoint(ckpt), ckc, dev)
    P = m._protenix
    with _TT.levers(m._levers):
        fi = P._atom_feat_inputs(feats)
        N, S, tt = fi["N"], fi["S"], P._tt
        Mmat = S.t() / (S.t().sum(-1, keepdim=True) + 1e-6)
        dm = feats["deletion_mean"]; dm = dm.reshape(-1, 1) if dm.dim() == 1 else dm
        s = P.input_aae(tt(feats["ref_pos"]), tt(fi["ref_charge_asinh"]), tt(feats["ref_mask"].reshape(N, 1).float()),
                        tt(fi["f_in"].float()), tt(fi["d"]), tt(fi["v"]), tt(fi["invd"]), fi["mt"], tt(Mmat),
                        tt(feats["restype"]), tt(feats["profile"]), tt(dm))
        s = P._to_host(s)[:fi["NT"]].float()
    print("arch", "wh" if _TT.is_wormhole() else "bh", "N_atom", N, "N_token", fi["NT"])
    print("s_inputs", rel(s.reshape(ref.shape), ref))
    print("s_inputs[:, :384] (atom encoder part)", rel(s.reshape(ref.shape)[:, :384], ref[:, :384]))


if __name__ == "__main__":
    main()
