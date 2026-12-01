"""Per-op local error of the device trunk vs upstream float64, from a pf_op_capture dump (perf/opendde_v2, card-free).

usage (opendde-v2 ref venv): python -I pf_op_error.py <checkpoint> <capture.pt> [--threads 8] [--out op_error.json]
For each captured (block, op): upstream's op runs in float64 on the device's own input z, so the reading is that op's
error alone. Columns:
  upd/z      |update| / |z_in| (how much the op moves z)
  rel_upd    |u_tt - u_f64| / |u_f64|
  rel_z      |z_tt_out - z_f64_out| / |z_f64_out|  (the op's contribution to trunk z error)
  floor_z    the same for float64's output merely rounded to bf16 (what bf16 storage alone costs)
  gain       <u_tt, u_f64> / <u_f64, u_f64>  (1.0 = no systematic scale on the update)
  zdrift     <z_tt_out - z_f64_out, z_in> / |z_in|^2 x 1e4  (error along z itself: what grows |z| over the stack;
             rne_drift is the same for float64 merely rounded to bf16)
"""
import argparse
import json

import torch

UP = {"triangle_multiplication_start": "tri_mul_out", "triangle_multiplication_end": "tri_mul_in",
      "triangle_attention_start": "tri_att_start", "triangle_attention_end": "tri_att_end",
      "transition_z": "pair_transition"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("capture")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from runner.batch_inference import build_predict_config
    from runner.inference import InferenceRunner
    cap = torch.load(a.capture, weights_only=False)
    cfg = build_predict_config(out_dir="/tmp/pf_op_error", dtype="fp32", device="cpu", model_name="opendde_v2",
                               load_checkpoint_path=a.ckpt, trimul_kernel="torch", triatt_kernel="torch",
                               enable_tf32=False, use_msa=True)
    model = InferenceRunner(cfg).model
    pfx = cap["block_prefix"]
    blocks, res = {}, {}
    print(f"{'block.op':40s} {'upd/z':>8s} {'rel_upd':>8s} {'rel_z':>8s} {'floor_z':>8s} {'gain':>8s} {'zdrift':>8s} {'rne_dr':>8s}")
    for key, r in cap["rec"].items():
        b, op = key.split(".", 1)
        if b not in blocks:  # the block upstream built from this checkpoint, promoted to float64
            stack = model
            for part in pfx.rstrip(".").split("."):
                stack = getattr(stack, part)
            blocks[b] = stack[int(b)].double().eval()
        mod = getattr(blocks[b], UP[op])
        zin = r["z_in"].double()
        N = zin.shape[0]
        mask = torch.ones(N, N, dtype=torch.float64)
        with torch.no_grad():
            if op == "triangle_attention_end":  # upstream transposes z (and the mask) around this op
                u = mod(zin.transpose(0, 1).contiguous(), mask=mask, triangle_attention="torch").transpose(0, 1)
            elif op == "transition_z":
                u = mod(zin)
            elif op.startswith("triangle_attention"):
                u = mod(zin, mask=mask, triangle_attention="torch")
            else:
                u = mod(zin, mask=mask, triangle_multiplicative="torch")
        zout_ref = zin + u
        zout = r["z_out"].double()
        u_tt = zout - zin if r["add_to_input"] else zout
        if not r["add_to_input"]:
            zout = zin + u_tt
        d = dict(upd_z=(u.norm() / zin.norm()).item(),
                 rel_upd=((u_tt - u).norm() / u.norm()).item(),
                 rel_z=((zout - zout_ref).norm() / zout_ref.norm()).item(),
                 floor_z=((zout_ref.to(torch.bfloat16).double() - zout_ref).norm() / zout_ref.norm()).item(),
                 gain=((u_tt * u).sum() / (u * u).sum()).item(),
                 zdrift=1e4 * (((zout - zout_ref) * zin).sum() / (zin * zin).sum()).item(),
                 rne_drift=1e4 * (((zout_ref.to(torch.bfloat16).double() - zout_ref) * zin).sum() / (zin * zin).sum()).item())
        res[key] = d
        print(f"{key:40s} " + " ".join(f"{v:8.5f}" for v in d.values()), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
