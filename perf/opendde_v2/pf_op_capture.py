"""Record each z op's (input, output) inside chosen trunk pairformer blocks on the device (perf/opendde_v2, card-bound).

usage: python perf/opendde_v2/pf_op_capture.py <checkpoint> <PairformerStack golden.pt> <out.pt> [blocks, default 0,12,24,47] [sdpa_hifi]
sdpa_hifi builds the stack with tri_att_sdpa_hifi=True (fp32 softmax route, one k chunk).
Runs the main-trunk stack the way pf_block_parity does (serving lever set, bucketed_pairformer) on the golden's input.
For each listed block it stores z before and after tri_mul_out, tri_mul_in, tri_att_start, tri_att_end and transition_z
(bf16, cropped to the N valid tokens). pf_op_error.py then runs upstream's own op in float64 on the SAME input, so each
op's local error is separated from everything upstream of it."""
import sys
import torch

OPS = ("triangle_multiplication_start", "triangle_multiplication_end", "triangle_attention_start",
       "triangle_attention_end", "transition_z")


def main():
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    import tt_bio.tenstorrent as _TT
    import tt_bio.protenix_weights as PW
    from tt_bio import opendde as OD
    from tt_bio.protenix import bucketed_pairformer
    ckpt, gold, out = sys.argv[1], torch.load(sys.argv[2], weights_only=False), sys.argv[3]
    want = [int(b) for b in (sys.argv[4] if len(sys.argv) > 4 else "0,12,24,47").split(",")]
    hifi = "sdpa_hifi" in sys.argv[5:]
    if "rne_add" in sys.argv[5:]:  # test arm: residual adds rounded to nearest-even (perf/opendde_v2/rne_add.py)
        import rne_add
        rne_add.install()
    sd = OD.load_opendde_checkpoint(ckpt)
    C = OD.opendde_config(sd)
    kw = gold["kwargs"]
    s_in, z_in = (kw["s"], kw["z"]) if "s" in kw else gold["args"][:2]
    stack = gold["module"] + ".blocks."
    N = int(s_in.shape[0])
    n_blocks = 1 + max(int(k[len(stack):].split(".")[0]) for k in sd if k.startswith(stack))
    comb = {f"layers.{i}.{k}": v for i in range(n_blocks) for k, v in PW.remap_pairformer_block(
        {k[len(f'{stack}{i}.'):]: v for k, v in sd.items() if k.startswith(f"{stack}{i}.")}).items()}
    dev = _TT.get_device()
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    levers = OD.NORMAL_LEVERS if _TT.is_wormhole() else OD.BH_NORMAL_LEVERS
    host = lambda t: torch.Tensor(ttnn.to_torch(t)).float()[0, :N, :N].to(torch.bfloat16).clone()
    rec = {}
    with _TT.levers(_TT.model_levers(levers, levers, spec=None)):
        ckc = _TT.trunk_compute_kernel_config(ckc)  # the model's trunk runs at the lever-picked fidelity
        tri = int(sd[stack + "0.tri_att_start.linear.weight"].shape[0])
        att = int(sd[stack + "0.attention_pair_bias.linear_nobias_z.weight"].shape[0])
        pf = _TT.Pairformer(n_blocks, 32, [tri] * n_blocks, C["c_s"] // att, att, True, comb, ckc,
                            gated_move=True, accurate_softmax=_TT.accurate_softmax_site("opendde.trunk", default=True),
                            tri_att_sdpa_hifi=hifi)
        for b in want:
            for op in OPS:
                mod = getattr(pf.blocks[b], op)
                orig = mod.__call__

                def wrapped(z, *a, _b=b, _op=op, _orig=orig, **k):
                    zin = host(z)  # before the call: add_to_input may update z in place
                    r = _orig(z, *a, **k)
                    rec[f"{_b}.{_op}"] = dict(z_in=zin, z_out=host(r), add_to_input=bool(k.get("add_to_input")))
                    return r
                # instance attribute: Module.__call__ is looked up on the class, so patch via a thin subclass
                mod.__class__ = type(type(mod).__name__ + "Cap", (type(mod),), {"__call__": staticmethod(
                    lambda z, *a, _w=wrapped, **k: _w(z, *a, **k))})
        up = lambda t: ttnn.from_torch(t.float(), layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
        s, z = bucketed_pairformer(pf, up(s_in.reshape(1, N, C["c_s"])), up(z_in.reshape(1, N, N, C["c_z"])), dev)
    z_h = torch.Tensor(ttnn.to_torch(z)).reshape(N, N, C["c_z"]).double()
    zg = gold["output_f64"][1].reshape(N, N, C["c_z"]).double()
    print("fidelity", ckc.math_fidelity, "arch", "wh" if _TT.is_wormhole() else "bh", "N", N, "blocks", n_blocks, "captured", len(rec), "sdpa_hifi", hifi, "rne_add", "rne_add" in sys.argv[5:],
          "stack z rel_fro %.4f norm_ratio %.4f" % (((z_h - zg).norm() / zg.norm()).item(), (z_h.norm() / zg.norm()).item()),
          "levers", ",".join(sorted(levers)) if not isinstance(levers, str) else levers, flush=True)
    torch.save(dict(rec=rec, N=N, block_prefix=stack, ops=OPS), out)


if __name__ == "__main__":
    main()
