"""Card-free end-to-end check of a precision map: the upstream fold (fp32, CPU, upstream defaults 10 cycles / 200 steps /
5 samples) with chosen families' linears run in emulated chip formats (prec_emu.QLinear). CONFIDENTIAL.

    venv/bin/python -I e2e_emu.py --arm 'NAME=REGEX@w:a:fid;REGEX@w:a:fid' --seed 0 --out out/e2e/<NAME>_s0.pt

Each REGEX matches nn.Linear qualified names in the whole model; the first matching rule wins, unmatched linears stay
fp32. A rule `STORE:REGEX@fmt` instead rounds the pair-shaped outputs ([.., N, N, c]) of every module whose name
matches to `fmt` (the activation written to DRAM: a block's z, an update before its residual add), and `AB@fmt`
rounds the trimul einsum operands a and b (trimul_t1b8). An empty arm ('fp32=') is the reference. grade_e2e.py turns the saved coordinates into RMSD vs the fp32 fold of
the same seed, beside the fp32 seed-to-seed floor.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

WC = Path.home() / "conf/opendde-v2/wcprec"
sys.path.insert(0, str(WC))
sys.path.insert(0, str(WC / "src/OpenDDE-beta-opendde-v2-release-rc"))
from prec_emu import FMT, QLinear  # noqa: E402

CKPT = Path.home() / "conf/opendde-v2/drop/opendde_v2_rc_bf16.pt"


def parse_arm(s):
    name, _, rules = s.partition("=")
    out = []
    for r in filter(None, rules.split(";")):
        rx, _, fmt = r.rpartition("@")
        out.append((re.compile(rx), tuple(fmt.split(":"))))
    return name, out


def pair_round(fmt):
    q = FMT[fmt]

    def r(t):
        if torch.is_tensor(t) and t.dim() >= 3 and t.shape[-2] == t.shape[-3]:
            return q(t.double()).to(t.dtype)
        return t

    def hook(_m, _i, out):
        return tuple(r(t) for t in out) if isinstance(out, tuple) else r(out)
    return r, hook


def patch_store(model, rules):
    hits = {}
    for i, (rx, fmt) in enumerate(rules):
        if rx.pattern == "AB":
            from opendde.model.triangular.triangular import TriangleMultiplicativeUpdate as T
            r, _ = pair_round(fmt[0])
            comb = T._combine_projections
            T._combine_projections = lambda self, a, b, _c=comb, _r=r: _c(self, _r(a), _r(b))
            hits[f"AB{i}"] = 1
            continue
        _, hook = pair_round(fmt[0])
        for n, m in model.named_modules():
            if n and rx.search(n):
                m.register_forward_hook(hook)
                hits[f"S{i}"] = hits.get(f"S{i}", 0) + 1
    return hits


def patch(model, rules):
    hits = {}
    for n, m in list(model.named_modules()):
        if not isinstance(m, nn.Linear):
            continue
        for i, (rx, arm) in enumerate(rules):
            if rx.search(n):
                parent, _, leaf = n.rpartition(".")
                setattr(model.get_submodule(parent), leaf, QLinear(m, arm))
                hits[i] = hits.get(i, 0) + 1
                break
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feature", default="msa")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from runner.batch_inference import build_predict_config
    from runner.inference import InferenceRunner
    from opendde.utils.seed import seed_everything

    job = json.loads((WC / f"inputs/{a.feature}.json").read_text())[0]
    flags = {"use_msa": False, **json.loads((WC / "inputs/flags.json").read_text())[a.feature]}
    out_dir = Path(a.out).with_suffix("")
    cfg = build_predict_config(out_dir=str(out_dir), device="cpu", model_name="opendde_v2",
                               load_checkpoint_path=str(CKPT), trimul_kernel="torch", triatt_kernel="torch",
                               enable_tf32=False, **flags)
    rnr = InferenceRunner(cfg)
    name, rules = parse_arm(a.arm)
    store = [(re.compile(rx.pattern[6:]) if rx.pattern.startswith("STORE:") else rx, f) for rx, f in rules
             if rx.pattern.startswith("STORE:") or rx.pattern == "AB"]
    hits = patch(rnr.model, [r for r in rules if not (r[0].pattern.startswith("STORE:") or r[0].pattern == "AB")])
    hits.update(patch_store(rnr.model, store))
    held = {}
    predict = rnr.predict

    def keep(data):
        held["pred"] = predict(data)
        return held["pred"]

    rnr.predict = keep
    t0 = time.time()
    seed_everything(seed=a.seed, deterministic=rnr.configs.deterministic)
    rnr.predict_job(job, a.seed)
    pred = held["pred"]
    keep_keys = {k: v.detach().cpu() for k, v in pred.items() if isinstance(v, torch.Tensor)}
    torch.save({"arm": a.arm, "name": name, "seed": a.seed, "hits": hits, "wall_s": time.time() - t0,
                "pred": keep_keys}, a.out)
    print(name, a.seed, "hits", hits, "keys", sorted(keep_keys), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
