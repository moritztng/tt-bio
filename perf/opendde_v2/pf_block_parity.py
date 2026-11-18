"""One trunk pairformer block on the device vs an upstream float64 golden (perf/opendde-v2, card-bound).

usage: [TT_BIO_LEVERS=normal+x] python perf/opendde-v2/pf_block_parity.py <checkpoint> <golden.pt>
The golden holds {s, z, s_out, z_out, block, N[, bias]} from the upstream module (float64 output) on the same
checkpoint: random inputs from ~/conf/opendde-v2/tools/capture_pf.py, or real activations converted from a opendde-v2-ref
capture. The block is built the way the model builds it and runs through the same pad-mask-slice helper
(protenix.bucketed_pairformer), under the serving lever set of this arch; `bias` is the refiner's extra_attn_bias.

TT_BIO_LEVERS grades another set through the same build (normal = this arch's serving set, see model_levers).

A opendde-v2-ref PairformerBlock capture (wcprec goldens, e.g. pairformer_stack.blocks.24) runs that one block; a
opendde-v2-ref PairformerStack capture (cls == "PairformerStack", e.g. structural_token_refiner) is taken as is: every
block of that stack runs, compared against the capture's float64 output, with its fp32 CPU output as the floor."""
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
    from tt_bio.protenix import bucketed_pairformer
    ckpt, gold = sys.argv[1], torch.load(sys.argv[2], weights_only=False)
    sd = OD.load_opendde_checkpoint(ckpt)
    C = OD.opendde_config(sd)
    floor = None
    if gold.get("cls") in ("PairformerStack", "PairformerBlock"):
        kw, out, cls = gold["kwargs"], gold["output_f64"], gold["cls"]
        floor = gold["output"]
        s_in, z_in = (kw["s"], kw["z"]) if "s" in kw else gold["args"][:2]  # the trunk stack is called positionally
        gold = dict(block=gold["module"] if cls == "PairformerBlock" else f"{gold['module']}.blocks.0",
                    N=int(s_in.shape[0]), s=s_in, z=z_in, bias=kw.get("extra_attn_bias"), s_out=out[0], z_out=out[1],
                    stack=gold["module"] + ".blocks." if cls == "PairformerStack" else None)
    stack = gold.get("stack")
    pfx = gold["block"] + "."
    if stack:
        n_blocks = 1 + max(int(k[len(stack):].split(".")[0]) for k in sd if k.startswith(stack))
        comb = {f"layers.{i}.{k}": v for i in range(n_blocks) for k, v in PW.remap_pairformer_block(
            {k[len(f'{stack}{i}.'):]: v for k, v in sd.items() if k.startswith(f"{stack}{i}.")}).items()}
    else:
        n_blocks = 1
        comb = {f"layers.0.{k}": v for k, v in PW.remap_pairformer_block(
            {k[len(pfx):]: v for k, v in sd.items() if k.startswith(pfx)}).items()}
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    levers = OD.NORMAL_LEVERS if _TT.is_wormhole() else OD.BH_NORMAL_LEVERS
    N = gold["N"]
    site = "opendde.refiner" if pfx.startswith("structural_token_refiner.") else "opendde.trunk"
    with _TT.levers(_TT.model_levers(levers, levers, spec=None)):
        tri = int(sd[pfx + "tri_att_start.linear.weight"].shape[0])
        att = int(sd[pfx + "attention_pair_bias.linear_nobias_z.weight"].shape[0])
        pf = _TT.Pairformer(n_blocks, 32, [tri] * n_blocks, C["c_s"] // att, att, True, comb, ckc,
                            gated_move=True, accurate_softmax=_TT.accurate_softmax_site(site, default=True))
        up = lambda t: ttnn.from_torch(t.float(), layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
        bias = gold.get("bias")
        s, z = bucketed_pairformer(pf, up(gold["s"].reshape(1, N, C["c_s"])), up(gold["z"].reshape(1, N, N, C["c_z"])),
                                   dev, extra_attn_bias=None if bias is None else up(bias.reshape(1, 1, N, N)))
    s_h = torch.Tensor(ttnn.to_torch(s)).reshape(N, C["c_s"])
    z_h = torch.Tensor(ttnn.to_torch(z)).reshape(N, N, C["c_z"])
    print("levers", ",".join(sorted(_TT.model_levers(levers, levers, spec=None))))
    print("arch", "wh" if _TT.is_wormhole() else "bh", "stack" if stack else "block", stack or gold["block"],
          "blocks", n_blocks, "N", N, "c_s", C["c_s"], "c_z", C["c_z"])
    print("s", rel(s_h, gold["s_out"]))
    print("z", rel(z_h, gold["z_out"]))
    if floor is not None:
        print("cpu_fp32_floor s", rel(floor[0], gold["s_out"]), "z", rel(floor[1], gold["z_out"]))


if __name__ == "__main__":
    main()
