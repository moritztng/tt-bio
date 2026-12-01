"""Which bf16 rounding or softmax temperature reproduces the device's per-op update (perf/opendde_v2, card-free).

usage (opendde-v2 ref venv): python -I pf_op_fit.py <checkpoint> <capture.pt> <block.op> [<block.op> ...]
For each op from a pf_op_capture dump, upstream's op runs in float64 on the device's input under one emulation arm at
a time and prints gain (<u_arm, u_f64>/|u_f64|^2) and dist_tt (|u_tt - u_arm| / |u_f64|). The arm whose gain and
dist_tt match the device's (gain_tt, dist_tt of the plain f64 arm) is the device's error mechanism."""
import sys

import torch

from pf_op_error import UP  # noqa: E402  (same directory)


def main():
    ckpt, capture, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
    torch.set_num_threads(8)
    from runner.batch_inference import build_predict_config
    from runner.inference import InferenceRunner
    import opendde.model.triangular.layers as L
    cap = torch.load(capture, weights_only=False)
    cfg = build_predict_config(out_dir="/tmp/pf_op_fit", dtype="fp32", device="cpu", model_name="opendde_v2",
                               load_checkpoint_path=ckpt, trimul_kernel="torch", triatt_kernel="torch",
                               enable_tf32=False, use_msa=True)
    model = InferenceRunner(cfg).model
    stack = model
    for part in cap["block_prefix"].rstrip(".").split("."):
        stack = getattr(stack, part)
    soft = L.softmax_no_cast
    bf = lambda t: t.to(torch.bfloat16).to(t.dtype)
    leaves = lambda m, kinds: [x for x in m.modules() if type(x).__name__ in kinds]
    for key in keys:
        b, op = key.split(".", 1)
        mod = getattr(stack[int(b)], UP[op]).double().eval()
        r = cap["rec"][key]
        zin = r["z_in"].double()
        u_tt = r["z_out"].double() - zin
        N = zin.shape[0]
        mask = torch.ones(N, N, dtype=torch.float64)

        def run():
            with torch.no_grad():
                if op == "triangle_attention_end":
                    return mod(zin.transpose(0, 1).contiguous(), mask=mask, triangle_attention="torch").transpose(0, 1)
                if op == "transition_z":
                    return mod(zin)
                if op.startswith("triangle_attention"):
                    return mod(zin, mask=mask, triangle_attention="torch")
                return mod(zin, mask=mask, triangle_multiplicative="torch")

        def arm(lin=(), soft_t=1.0, soft_bf=False, in_bf=False):
            hs = [m.register_forward_hook(lambda _m, _i, o: bf(o)) for m in leaves(mod, lin)]
            L.softmax_no_cast = lambda t, dim=-1: (lambda p: bf(p) if soft_bf else p)(soft(t * soft_t, dim))
            nonlocal zin
            z0 = zin
            if in_bf:
                zin = bf(zin)
            try:
                return run()
            finally:
                zin = z0
                L.softmax_no_cast = soft
                for h in hs:
                    h.remove()

        u = arm()
        print(f"== {key}  |u|/|z| {(u.norm() / zin.norm()).item():.4f}  device: gain "
              f"{((u_tt * u).sum() / (u * u).sum()).item():.5f} rel_upd {((u_tt - u).norm() / u.norm()).item():.5f}")
        arms = {"bf16 LayerNorm out": dict(lin=("LayerNorm",)),
                "bf16 Linear out": dict(lin=("Linear", "LinearNoBias", "OpenfoldLinear")),
                "bf16 LN+Linear out": dict(lin=("LayerNorm", "Linear", "LinearNoBias", "OpenfoldLinear")),
                "bf16 softmax probs": dict(soft_bf=True),
                "bf16 LN+Linear+softmax": dict(lin=("LayerNorm", "Linear", "LinearNoBias", "OpenfoldLinear"), soft_bf=True),
                "softmax temp 0.98": dict(soft_t=0.98), "softmax temp 0.95": dict(soft_t=0.95),
                "softmax temp 1.02": dict(soft_t=1.02)}
        for name, kw in arms.items():
            if op == "transition_z" and "soft" in name:
                continue
            ue = arm(**kw)
            print(f"  {name:26s} gain {((ue * u).sum() / (u * u).sum()).item():.5f}  rel_vs_f64 "
                  f"{((ue - u).norm() / u.norm()).item():.5f}  dist_tt {((u_tt - ue).norm() / u.norm()).item():.5f}",
                  flush=True)


if __name__ == "__main__":
    main()
