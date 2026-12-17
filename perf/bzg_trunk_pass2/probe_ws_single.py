#!/usr/bin/env python3
"""ws_single correctness on one chip: the single-track Transition plus residual on a 3-D s [1, S, 384]
(hidden 1536), through today's six-op path and through `ws_single` (one swiglu program), each against a float64
reference of `s + fc3(silu(LN(s) w1) * (LN(s) w2))` on the same bf16 input. Random 1/sqrt(K) weights.
A correct lever reads at or below the six-op error; a wrong one reads orders of magnitude above it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--scale", type=float, default=20.0, help="std of s")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2

    torch.manual_seed(0)
    c, h = 384, 1536
    # torch Linear layout [out, in]; Transition.torch_to_tt transposes.
    w = {"norm.weight": 1 + 0.1 * torch.randn(c), "norm.bias": 0.1 * torch.randn(c),
         "fc1.weight": torch.randn(h, c) / c ** 0.5, "fc2.weight": torch.randn(h, c) / c ** 0.5,
         "fc3.weight": torch.randn(c, h) / h ** 0.5}
    s_bf = (a.scale * torch.randn(1, a.S, c)).to(torch.bfloat16)
    x = s_bf.double()
    ln = torch.nn.functional.layer_norm(x, (c,), w["norm.weight"].double(), w["norm.bias"].double(), 1e-5)
    hid = torch.nn.functional.silu(ln @ w["fc1.weight"].double().t()) * (ln @ w["fc2.weight"].double().t())
    upd = hid @ w["fc3.weight"].double().t()
    ref = x + upd

    dev = T.get_device()
    ckc = ttnn.types.BlackholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                  fp32_dest_acc_en=True, packer_l1_acc=True)
    res = {}
    for name, extra in (("six_op", set()), ("ws_single", {"ws_single", "ws_hsplit"})):
        with T.levers(set(boltz2.BH_LEVERS_NORMAL) | extra):
            mod = T.Transition(dict(w), ckc)
            st = ttnn.from_torch(s_bf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if extra:
                out = mod(st, add_to_input=True)
            else:
                out = ttnn.add_(st, mod(st))
            got = ttnn.to_torch(out).double().reshape(ref.shape)
        d = got - ref
        res[name] = dict(rel_rms=float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()),
                         rel_rms_vs_update=float(d.pow(2).mean().sqrt() / upd.pow(2).mean().sqrt()),
                         max_abs=float(d.abs().max()), finite=bool(torch.isfinite(got).all()))
    fl = ref.to(torch.bfloat16).double() - ref
    res["bf16_floor_rel_rms"] = float(fl.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
    res["S"], res["scale"] = a.S, a.scale
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
