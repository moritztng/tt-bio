"""Write a tt-bio trunk-cache entry whose trunk tensors are upstream's: the TT fold then runs its own diffusion and
confidence head on upstream's fp32 trunk. CONFIDENTIAL (perf/opendde_v2).

    python inject.py --entry cache_tt/<key>.pt --gold up_8c5h_s42/conf_seed42.pt --out cache_up/ [--keys s_trunk,z_trunk]

c_l and p_lm (atom-encoder outputs, input-embedder only) stay TT's. --keys picks which trunk tensors are replaced, so
s_inputs, s_trunk and z_trunk can be injected one at a time."""
import argparse
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default="s_inputs,s_trunk,z_trunk")
    a = ap.parse_args()
    e = torch.load(a.entry, weights_only=False)
    kw = torch.load(a.gold, weights_only=False)["kwargs"]
    for k in a.keys.split(","):
        up = kw[k].detach().float().reshape(e[k].shape)
        rel = float((e[k].float() - up).norm() / up.norm())
        print(f"{k}: {tuple(e[k].shape)} {e[k].dtype}, rel_fro TT vs upstream {rel:.4f}")
        e[k] = up.to(e[k].dtype) if k != "z_trunk" else up
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(e, out / Path(a.entry).name)


if __name__ == "__main__":
    main()
