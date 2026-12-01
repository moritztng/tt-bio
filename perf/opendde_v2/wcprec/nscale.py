"""Triangle einsum error vs float64 as the token count grows, per fidelity and dest mode (prec_emu.fid_mm).

The block golden is 116 tokens; the einsum contracts over tokens, so a bf16 dest (rounded after every phase of every
32-wide K tile) adds error with N while an fp32 dest does not. Synthetic bf16 operands, C channels, output rounded to
bf16 as the chip writes it. CPU only, ~1 GB at 1024: python -I nscale.py [--offset 0.5]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prec_emu import bf16, fid_mm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="128,512,1024")
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--offsets", default="0,0.5", help="operand mean, for coherent sums")
    ap.add_argument("--fids", default="HiFi3,HiFi2,HiFi2b,HiFi3b")
    a_ = ap.parse_args()
    torch.manual_seed(0)
    fids = a_.fids.split(",")
    for n in map(int, a_.sizes.split(",")):
        for off in map(float, a_.offsets.split(",")):
            a = bf16(torch.randn(a_.channels, n, n, dtype=torch.float64) + off)
            b = bf16(torch.randn(a_.channels, n, n, dtype=torch.float64) + off)
            ref = a @ b
            r = {}
            for f in fids:
                y = bf16(torch.stack([fid_mm(a[c], b[c], f) for c in range(a_.channels)]))
                r[f] = ((y - ref).pow(2).mean() / ref.pow(2).mean()).sqrt().item()
            print(n, off, " ".join(f"{k}={v:.3e}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
