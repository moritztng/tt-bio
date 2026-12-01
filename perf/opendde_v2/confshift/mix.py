"""Upstream OpenDDE v2 confidence head (fp32, CPU) on upstream trunk tensors with coordinates from other runs.
CONFIDENTIAL (perf/opendde_v2). Card-free stage split for the confidence shift: the head is a function of
(s_inputs, s_trunk, z_trunk, coords); holding upstream's trunk fixed and swapping in TT / GPU coordinates says whether
the coordinates carry the shift.

    venv/bin/python -I mix.py --gold conf_seed42.pt --order <upstream dump sample_0.cif> \
        --set up=gold --set tt_bh_s42=<dir with *_sample_[0-4].cif> ... [--trunk tt=<trunk.pt>] --out mix.json

--trunk NAME=<pt> loads {"s_inputs","s_trunk","z_trunk"} (TT trunk dump or an up_capture conf pt) and runs every coordinate set against it too.
--trunk NAME=<pt>:z_trunk,s_trunk swaps in only those keys over upstream's trunk (attributes the shift to one tensor).
"""
import argparse
import glob
import json
from pathlib import Path

import gemmi
import torch


def atoms(cif):
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    out = []
    for ch in st[0]:
        for r in ch:
            for a in r:
                out.append(((r.subchain, r.label_seq or r.seqid.num, r.name, a.name), (a.pos.x, a.pos.y, a.pos.z)))
    return out


def coords_in_order(cif, order):
    m = dict(atoms(cif))
    return torch.tensor([m[k] for k in order], dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--trunk", action="append", default=[])
    ap.add_argument("--ckpt", default=str(Path.home() / "conf/opendde-v2/drop/opendde_v2_rc_bf16.pt"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from runner.batch_inference import build_predict_config
    from runner.inference import InferenceRunner
    from opendde.model.sample_confidence import calculate_ptm, _confidence_bin_configs, get_bin_params, logits_to_score

    g = torch.load(a.gold, weights_only=False)
    kw = g["kwargs"]
    cfg = build_predict_config(out_dir="/tmp/confshift_mix", dtype="fp32", device="cpu", model_name="opendde_v2",
                               load_checkpoint_path=a.ckpt, trimul_kernel="torch", triatt_kernel="torch",
                               enable_tf32=False, use_msa=True)
    rnr = InferenceRunner(cfg)
    head = rnr.model.confidence_head.eval()
    bins = _confidence_bin_configs(rnr.configs)
    ifd = kw["input_feature_dict"]
    has_frame = ifd["has_frame"] if "has_frame" in ifd else None
    order = [k for k, _ in atoms(a.order)]
    gold_x = kw["x_pred_coords"]
    dump_x = coords_in_order(a.order, order)
    res = {"order_check_max_abs_A": float((dump_x - gold_x.reshape(-1, gold_x.shape[-2], 3)[0]).abs().max())}

    def score(trunk, x):
        k = dict(kw)
        k.update(trunk)
        k["x_pred_coords"] = x.reshape(gold_x.shape[:-2] + x.shape[-2:]) if x.dim() == 3 and gold_x.dim() == 4 else x
        with torch.no_grad():
            plddt, pae, pde, _ = head(**k)
        pae = pae.reshape(-1, *pae.shape[-3:])
        prob = torch.softmax(pae.double(), -1)
        hf = has_frame if has_frame is not None else torch.ones(pae.shape[-2], dtype=torch.bool)
        ptm = calculate_ptm(prob, hf, **get_bin_params(bins.pae))
        pl = logits_to_score(plddt.reshape(-1, *plddt.shape[-2:]), **get_bin_params(bins.plddt)).mean(-1)
        return dict(ptm=[round(float(v), 5) for v in ptm], ptm_mean=round(float(ptm.mean()), 5),
                    plddt_mean=round(float(pl.mean()), 5)), (plddt, pae, pde)

    # The TT seam hands the head a bf16 z_trunk (_SEAM_BF16); this arm prices that rounding alone.
    trunks = {"up": {}, "up_zbf16": {"z_trunk": kw["z_trunk"].to(torch.bfloat16).float()}}
    for t in a.trunk:
        name, p = t.split("=", 1)
        p, _, keys = p.partition(":")
        keys = keys.split(",") if keys else ("s_inputs", "s_trunk", "z_trunk")
        d = torch.load(p, weights_only=False)
        d = d.get("kwargs", d)  # an up_capture conf_seed*.pt nests the trunk under the head's kwargs
        trunks[name] = {k: d[k].float().reshape(kw[k].shape) for k in keys if k in d}
    sets = {}
    for s in a.set:
        name, p = s.split("=", 1)
        if p == "gold":
            sets[name] = gold_x.reshape(-1, gold_x.shape[-2], 3)
        else:
            cifs = sorted(glob.glob(str(Path(p) / "*_sample_[0-9].cif")))
            sets[name] = torch.stack([coords_in_order(c, order) for c in cifs])
    for tn, tr in trunks.items():
        for sn, x in sets.items():
            r, logits = score(tr, x)
            if tn == "up" and sn == "up":
                go = g["output"]
                r["self_check_pae_max_abs"] = float((logits[1].reshape(-1) - go[1].reshape(-1)).abs().max())
            res[f"{tn}_trunk|{sn}_coords"] = r
            print(tn, sn, r, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
