"""Card-free end-to-end check of a precision map: the upstream fold (fp32, CPU, upstream defaults 10 cycles / 200 steps /
5 samples) with chosen families' linears run in emulated chip formats (prec_emu.QLinear). CONFIDENTIAL.

    venv/bin/python -I e2e_emu.py --arm 'NAME=REGEX@w:a:fid;REGEX@w:a:fid' --seed 0 --out out/e2e/<NAME>_s0.pt

Each REGEX matches nn.Linear qualified names in the whole model; the first matching rule wins, unmatched linears stay
fp32. An empty arm ('fp32=') is the reference. grade_e2e.py turns the saved coordinates into RMSD vs the fp32 fold of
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
from prec_emu import QLinear  # noqa: E402

CKPT = Path.home() / "conf/opendde-v2/drop/opendde_v2_rc_bf16.pt"


def parse_arm(s):
    name, _, rules = s.partition("=")
    out = []
    for r in filter(None, rules.split(";")):
        rx, _, fmt = r.rpartition("@")
        out.append((re.compile(rx), tuple(fmt.split(":"))))
    return name, out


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
    hits = patch(rnr.model, rules)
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
