"""Upstream's trunk stack in float64 with z stored at reduced precision after every op (perf/opendde_v2, card-free).

usage (opendde-v2 ref venv): python pf_stack_emul.py <checkpoint> <PairformerStack golden.pt> [arm ...]
arms: f64 (no rounding), rne (z rounded to bf16 after every op, round-to-nearest-even, as the device stores it),
blk (bf16 after every block only), trunc (bf16 by truncation after every op).
Prints z rel_fro and norm ratio against the golden's float64 output, the same numbers pf_op_capture prints for the
device (BH ship 0.1035 / 1.041, levers off 0.1034 / 1.044). An arm that lands there is the device's mechanism."""
import sys

import torch


def bf_rne(t):
    return t.to(torch.bfloat16).to(t.dtype)


def bf_trunc(t):
    f = t.float().contiguous()
    return (f.view(torch.int32) & ~0xFFFF).view(torch.float32).to(t.dtype)


def main():
    ckpt, gold = sys.argv[1], torch.load(sys.argv[2], weights_only=False)
    arms = sys.argv[3:] or ["f64", "blk", "rne"]
    torch.set_num_threads(int(__import__("os").environ.get("THREADS", "8")))
    from runner.batch_inference import build_predict_config
    from runner.inference import InferenceRunner
    cfg = build_predict_config(out_dir="/tmp/pf_stack_emul", dtype="fp32", device="cpu", model_name="opendde_v2",
                               load_checkpoint_path=ckpt, trimul_kernel="torch", triatt_kernel="torch",
                               enable_tf32=False, use_msa=True)
    model = InferenceRunner(cfg).model
    stack = model
    for part in gold["module"].split("."):
        stack = getattr(stack, part)
    blocks = [b.double().eval() for b in stack.blocks]
    kw = gold["kwargs"]
    z0 = (kw["z"] if "z" in kw else gold["args"][1]).double()
    N = z0.shape[-2]
    z0 = z0.reshape(N, N, -1)
    ref = gold["output_f64"][1].double().reshape(N, N, -1)
    mask = torch.ones(N, N, dtype=torch.float64)
    for arm in arms:
        op_r = {"rne": bf_rne, "trunc": bf_trunc}.get(arm, lambda t: t)
        blk_r = bf_rne if arm == "blk" else (lambda t: t)
        z = op_r(bf_rne(z0)) if arm != "f64" else z0.clone()  # the device receives z in bf16
        with torch.no_grad():
            for i, b in enumerate(blocks):
                z = op_r(z + b.tri_mul_out(z, mask=mask, triangle_multiplicative="torch"))
                z = op_r(z + b.tri_mul_in(z, mask=mask, triangle_multiplicative="torch"))
                z = op_r(z + b.tri_att_start(z, mask=mask, triangle_attention="torch"))
                zt = z.transpose(0, 1).contiguous()
                z = op_r(z + b.tri_att_end(zt, mask=mask, triangle_attention="torch").transpose(0, 1))
                z = blk_r(op_r(z + b.pair_transition(z)))
                if i in (11, 23, 35):
                    print(f"  {arm} after block {i}: |z|={z.norm().item():.1f}", flush=True)
        print(f"{arm}: z rel_fro {((z - ref).norm() / ref.norm()).item():.4f} "
              f"norm_ratio {(z.norm() / ref.norm()).item():.4f}", flush=True)


if __name__ == "__main__":
    main()
