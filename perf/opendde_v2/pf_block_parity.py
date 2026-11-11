"""One trunk pairformer block on the device vs an upstream float64 golden (perf/opendde-v2, card-bound).

usage: python perf/opendde-v2/pf_block_parity.py <checkpoint> <golden.pt>
The golden holds {s, z, pair_mask, s_out, z_out, block} from the upstream module in float64 on the same
checkpoint. The block is built the way the trunk builds it, under the serving lever set of this arch."""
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
    import tt_bio.protenix_weights as PW
    from tt_bio import opendde as OD
    ckpt, gold = sys.argv[1], torch.load(sys.argv[2], weights_only=True)
    sd = OD.load_opendde_checkpoint(ckpt)
    C = OD.opendde_config(sd)
    pfx = gold["block"] + "."
    comb = {f"layers.0.{k}": v for k, v in PW.remap_pairformer_block(
        {k[len(pfx):]: v for k, v in sd.items() if k.startswith(pfx)}).items()}
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    levers = OD.NORMAL_LEVERS if _TT.is_wormhole() else OD.BH_NORMAL_LEVERS
    N = gold["N"]
    with _TT.levers(_TT.model_levers(levers, levers, spec=None)):
        tri = int(sd[pfx + "tri_att_start.linear.weight"].shape[0])
        att = int(sd[pfx + "attention_pair_bias.linear_nobias_z.weight"].shape[0])
        pf = _TT.Pairformer(1, 32, [tri], C["c_s"] // att, att, True, comb, ckc,
                            gated_move=True, accurate_softmax=_TT.accurate_softmax_site("opendde.trunk", default=True))
        up = lambda t: ttnn.from_torch(t.float(), layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
        s, z = pf(up(gold["s"].reshape(1, N, C["c_s"])), up(gold["z"].reshape(1, N, N, C["c_z"])))
    s_h = torch.Tensor(ttnn.to_torch(s)).reshape(N, C["c_s"])
    z_h = torch.Tensor(ttnn.to_torch(z)).reshape(N, N, C["c_z"])
    print("arch", "wh" if _TT.is_wormhole() else "bh", "block", gold["block"], "N", N, "c_s", C["c_s"], "c_z", C["c_z"])
    print("s", rel(s_h, gold["s_out"]))
    print("z", rel(z_h, gold["z_out"]))


if __name__ == "__main__":
    main()
