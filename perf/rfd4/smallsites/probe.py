"""RFD4 small sites on one card: the pair recycle chain stage by stage, the pass-start cast, the pair bias on a
bfloat8_b pair against its bfloat16 copy, and the outer-product write. Wall time per call (synchronised, warm,
interleaved rounds) with AICLK sampled during the run.

    TT_VISIBLE_DEVICES=<card> python3 perf/rfd4/smallsites/probe.py --out <json> [--shapes 1x512 8x256 32x128 1x128]

The recycle chain as `Trunk._recycle` runs it under `pair_bfp8z`: rms_norm (bfp8 in, bfp8 out), typecast to bf16,
`_pair_proj_minimal_matmul`, add into the bfp8 initial pair. Two variants are tried and reported as declined when
the op refuses them: the matmul fed the bfp8 norm output (no cast), and the norm writing bf16 itself.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import ttnn  # noqa: E402

import clocksample  # noqa: E402

EPS, C, HEADS = 1e-5, 384, 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", nargs="+", default=["1x512", "8x256", "32x128", "1x128"])
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()

    from tt_bio import dit_pair_bias, outer_residual
    from tt_bio.rfd4.trunk import compute_kernel_config
    from tt_bio.tenstorrent import _pair_proj_minimal_matmul, _qkv_mm_config, get_device

    dev = get_device()
    ckc = compute_kernel_config()
    g = torch.Generator().manual_seed(0)
    up = lambda t, d=ttnn.bfloat16: ttnn.from_torch(t.contiguous(), dtype=d, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                                    device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    proj = up(torch.randn(C, C, generator=g) / C ** 0.5)
    norm_w = up(1 + 0.1 * torch.randn(1, 1, 1, C, generator=g))
    bias_wt = dit_pair_bias.rms_weight([torch.randn(C, HEADS, generator=g) / C ** 0.5 for _ in range(2)], dev)

    def timed(fn):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(a.reps):
            for t in fn():
                ttnn.deallocate(t)
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t0) / a.reps * 1e6

    def attempt(fn):
        try:
            return fn()
        except Exception as e:   # the op refuses this dtype: report it, the probe goes on
            return f"declined: {type(e).__name__}: {str(e).splitlines()[0][:160]}"

    res = []
    with clocksample.during() as clk:
        for sh in a.shapes:
            b, n = map(int, sh.split("x"))
            prev8 = up(torch.randn(b, n, n, C, generator=g), ttnn.bfloat8_b)
            init8 = up(torch.randn(b, n, n, C, generator=g), ttnn.bfloat8_b)
            pi, pj = up(torch.randn(b, 1, n, C, generator=g)), up(torch.randn(b, 1, n, C, generator=g))
            h8 = ttnn.rms_norm(prev8, weight=norm_w, epsilon=EPS, compute_kernel_config=ckc)
            hb = ttnn.typecast(h8, ttnn.bfloat16)
            p = _pair_proj_minimal_matmul(hb, proj, ckc, ttnn.bfloat16)
            zb16 = ttnn.typecast(prev8, ttnn.bfloat16)
            mm8 = lambda: ttnn.experimental.minimal_matmul(  # noqa: E731
                input_tensor=h8, weight_tensor=proj, bias_tensor=None, compute_kernel_config=ckc,
                dtype=ttnn.bfloat16, config=_qkv_mm_config(hb, proj))
            rms16 = lambda: ttnn.rms_norm(prev8, weight=norm_w, epsilon=EPS, compute_kernel_config=ckc,  # noqa: E731
                                          dtype=ttnn.bfloat16)
            bias = lambda z: dit_pair_bias.rms_pair_bias(z, bias_wt, EPS, HEADS, n_out=2)  # noqa: E731
            stages = {
                "rms": lambda: [ttnn.rms_norm(prev8, weight=norm_w, epsilon=EPS, compute_kernel_config=ckc)],
                "cast": lambda: [ttnn.typecast(h8, ttnn.bfloat16)],
                "mm": lambda: [_pair_proj_minimal_matmul(hb, proj, ckc, ttnn.bfloat16)],
                "add": lambda: [ttnn.add(init8, p, dtype=ttnn.bfloat8_b)],
                "bias_z8": lambda: bias(prev8),
                "bias_z16": lambda: bias(zb16),
                "outer": lambda: list({id(t): t for t in outer_residual.outer_residual(prev8, pi, pj) or ()}.values()),
            }
            r = {"shape": sh, "mm_declined": p is None, "outer_declined": not outer_residual.eligible(prev8, pi, pj), "us": {}}
            # variants: do they run, and do they give the shipped bits
            y = attempt(mm8)
            if isinstance(y, str):
                r["mm_bfp8_in"] = y
            else:
                r["mm_bfp8_in"] = "equal" if bool(torch.equal(ttnn.to_torch(y), ttnn.to_torch(p))) else "differs"
                ttnn.deallocate(y)
                stages["mm_bfp8_in"] = lambda: [mm8()]
            y = attempt(rms16)
            if isinstance(y, str):
                r["rms_bf16_out"] = y
            else:
                ref = torch.nn.functional.normalize(ttnn.to_torch(prev8).double(), dim=-1) * C ** 0.5
                ref = ref * ttnn.to_torch(norm_w).double()
                err = lambda t: float(((ttnn.to_torch(t).double() - ref).pow(2).mean() / ref.pow(2).mean()).sqrt())  # noqa: E731
                r["rms_bf16_out"] = {"rel_rms_vs_f64": err(y), "shipped_bfp8_rel_rms": err(h8)}
                ttnn.deallocate(y)
                stages["rms_bf16_out"] = lambda: [rms16()]
            b8, b16 = bias(prev8), bias(zb16)
            r["bias_z8_equals_z16"] = all(bool(torch.equal(ttnn.to_torch(x), ttnn.to_torch(y))) for x, y in zip(b8, b16))
            for t in b8 + b16:
                ttnn.deallocate(t)
            for _ in range(2):   # interleaved rounds
                for name, fn in stages.items():
                    r["us"].setdefault(name, []).append(round(timed(fn), 1))
            r["us"] = {k: min(v) for k, v in r["us"].items()}
            res.append(r)
            print(json.dumps(r), flush=True)
            for t in (prev8, init8, pi, pj, h8, hb, p, zb16):
                if t is not None:
                    ttnn.deallocate(t)
    Path(a.out).write_text(json.dumps(dict(rows=res, aiclk=clk.summary(), load=clk.load and max(clk.load)), indent=1))
    print(clk.line())


if __name__ == "__main__":
    main()
