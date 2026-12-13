"""Card-free replay of the confidence stage's host work at a given token count, from the live
tt_bio/protenix.py source (the ConfidenceHead methods are lifted with ast, so ttnn is never
imported). Times each host function the served fold runs after the chip's confidence pairformer:
per sample `_postprocess_read` (single track `_s_path`, plddt head, `_postprocess`), and once per
fold `distogram_logits` + `contact_probs` (keep_logits) and OpenDDE's second distogram.

    python host_replay.py --ckpt opendde_v2_rc_bf16.pt --n 256 512 1024 [--chains 5] [--samples 5]
Weights are the checkpoint's confidence head; activations are random (timing only, no values).
"""
import argparse
import ast
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]


def lift(cls_name, methods, path=ROOT / "tt_bio/protenix.py"):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    missing = set(methods) - {n.name for n in body}
    assert not missing, missing
    new = ast.ClassDef(name=cls_name, bases=[], keywords=[], body=body, decorator_list=[], type_params=[])
    mod = ast.Module(body=[new], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"torch": torch}
    exec(compile(mod, str(path), "exec"), ns)
    return ns[cls_name]


def conf_weights(ckpt):
    sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd)) if isinstance(sd, dict) else sd
    out = {}
    for k, v in sd.items():
        k2 = k[len("module."):] if k.startswith("module.") else k
        if k2.startswith("confidence_head."):
            out[k2[len("confidence_head."):]] = v.clone()
        elif k2.startswith("distogram_head."):
            out[k2] = v.clone()
    return out


def T(fn, *a, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter(); r = fn(*a); dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return r, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--chains", type=int, default=5)
    ap.add_argument("--atoms_per_token", type=float, default=7.8)
    ap.add_argument("--out")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT))
    from tt_bio.protenix_output import contact_probs
    from tt_bio.confidence_export import DISTOGRAM_GRID
    CH = lift("ConfidenceHead", ["_g", "_bias", "_s_path", "_plddt_logits", "_postprocess", "_ptm_iptm",
                                 "_chain_confidence"])
    w = conf_weights(a.ckpt)
    ch = CH.__new__(CH)
    ch._w = {k: v for k, v in w.items() if not k.startswith("distogram_head.")}
    ch._c_s = ch._w["input_strunk_ln.weight"].shape[0]
    nblk = 1 + max(int(k.split(".")[2]) for k in ch._w if k.startswith("pairformer_stack.blocks."))
    H = ch._w["pairformer_stack.blocks.0.attention_pair_bias.linear_nobias_z.weight"].shape[0]
    c_z = ch._w["pae_ln.weight"].shape[0]
    nbins = ch._w["linear_no_bias_pae.weight"].shape[0]
    ch._bias_scale = [1.0] * nblk
    dw = w["distogram_head.linear.weight"].float(); db = w["distogram_head.linear.bias"].float()
    grid = DISTOGRAM_GRID["opendde-v2"]
    torch.manual_seed(0)
    rows = []
    for N in a.n:
        NA = int(N * a.atoms_per_token)
        cut = sorted(torch.randperm(N - 1)[: a.chains - 1].add(1).tolist())
        asym = torch.zeros(N, dtype=torch.long)
        for c in cut:
            asym[c:] += 1
        a2t = torch.sort(torch.randint(0, N, (NA,))).values
        feats = {"asym_id": asym, "atom_to_token_idx": a2t,
                 "atom_to_tokatom_idx": torch.randint(0, ch._w["plddt_weight"].shape[0], (NA,))}
        s_t = torch.randn(N, ch._c_s)
        biases = [torch.randn(1, H, N, N).to(torch.bfloat16) for _ in range(nblk)]
        pae = torch.randn(1, N, N, nbins).to(torch.bfloat16)
        pde = torch.randn(1, N, N, nbins).to(torch.bfloat16)
        z_trunk = torch.randn(N, N, dw.shape[1])
        r = {"N": N, "c_z": c_z, "bins": nbins, "heads": H, "blocks": nblk, "threads": torch.get_num_threads()}
        # what `_postprocess_read` does after hostlane.read (the untilize is not replayed here)
        (pae_f, pde_f), r["cast_reshape"] = T(lambda: (pae.float().reshape(N, N, -1), pde.float().reshape(N, N, -1)))
        s_single, r["s_path"] = T(ch._s_path, s_t, [b.float() for b in biases])
        pl, r["plddt_logits"] = T(ch._plddt_logits, s_single, feats)
        _, r["postprocess"] = T(ch._postprocess, pae_f, pde_f, pl, feats, True)
        probs = torch.softmax(pae_f, -1)
        _, r["  softmax_pae"] = T(torch.softmax, pae_f, -1)
        _, r["  ptm_iptm"] = T(lambda: ch._ptm_iptm(pae_f, asym, probs=probs))
        _, r["  chain_conf"] = T(lambda: ch._chain_confidence(pae_f, asym, probs=probs))
        dl, r["distogram_logits"] = T(lambda: (lambda d: d + d.transpose(0, 1))(F.linear(z_trunk, dw, db)))
        _, r["contact_probs"] = T(contact_probs, dl, 8.0, grid)
        r["per_sample"] = r["cast_reshape"] + r["s_path"] + r["plddt_logits"] + r["postprocess"]
        r["per_fold"] = r["distogram_logits"] * 2 + r["contact_probs"]
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        print(json.dumps(rows[-1]), flush=True)
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(x) for x in rows) + "\n")


if __name__ == "__main__":
    main()
