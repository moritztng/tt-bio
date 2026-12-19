#!/usr/bin/env python3
"""Paired A/B harness for rfn-wh-tokffn token-track levers on Wormhole (.108).

Shares one host checkpoint dict across sequential arms on one chip, brackets baseline at start
and end, and reports wall_ms, delta_ms, delta_s_per_design (*0.015 at b4), and exact s_out diffs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import ttnn  # noqa: E402


ARMS = {
    "base_start": "",
    "mm_gate": "+tok_ffn_mm_gate",
    "mm_gres": "+tok_out_mm_gres",
    "adaln_nn": "+tok_adaln_node_norm",
    "attn_s4": "+tok_attn_stream",
    "attn_s2": "+tok_attn_stream,+tok_attn_hifi2",
    "pair_win": "+tok_out_mm_gres,+tok_adaln_node_norm",
    "pair_attn2": "+tok_out_mm_gres,+tok_adaln_node_norm,+tok_attn_stream,+tok_attn_hifi2",
    "stack_h4": "+tok_ffn_attn_fuse",
    "stack_h2": "+tok_ffn_attn_fuse,+tok_attn_hifi2",
    "stack_h2_f16": "+tok_ffn_attn_fuse,+tok_attn_hifi2,+tok_min_mm_f16",
    "base_end": "",
}


def _diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    af, bf = a.detach().double(), b.detach().double()
    d = af - bf
    den = float(bf.norm())
    rel_l2 = float(d.norm() / den) if den > 0 else float(d.norm())
    af1, bf1 = af.reshape(-1), bf.reshape(-1)
    cden = float(af1.norm() * bf1.norm())
    cos = float(torch.dot(af1, bf1) / cden) if cden > 0 else 1.0
    return {
        "max_abs": round(float(d.abs().max()), 6),
        "rel_l2": round(rel_l2, 6),
        "cos": round(cos, 8),
        "bit_exact": bool(torch.equal(a, b)),
    }


def _free_trunk(trunk, dev):
    try:
        trunk.release_traces(dev)
    except Exception:
        pass
    for t in trunk.device_weights().values():
        if hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    cached = getattr(trunk, "_masks", None)
    if cached is not None:
        for t in cached[2]:
            if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                ttnn.deallocate(t)
        trunk._masks = None
    gc.collect()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="nvidia/RFD4-Proteina")
    p.add_argument("--n", type=int, default=352)
    p.add_argument("--real", type=int, default=336)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--arms", default=",".join(ARMS.keys()))
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import engine as E
    from tt_bio.rfd4 import network as N
    from tt_bio.rfd4 import trunk as TR

    dev = T.get_device(trace="rfd4")
    state, config = N.load_checkpoint(E._resolve_weights(args.weights))
    cfg = config["nn"]
    state_nn = {k: v.float() for k, v in N._sub(state, "nn.").items()}
    del state

    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(args.batch, args.n, cfg["token_dim"], generator=g)
    z0 = torch.randn(args.batch, args.n, args.n, cfg["pair_repr_dim"], generator=g)
    c0 = [torch.randn(1, 1, cfg["dim_cond"], generator=g).expand(args.batch, args.n, -1).contiguous()
          for _ in range(args.depth)]
    mask = torch.ones(args.batch, args.n)
    mask[:, args.real:] = 0
    mc = mask[..., None]
    s0 = s0 * mc
    z0 = z0 * (mc[:, :, None] * mc[:, None, :])
    c0 = [c * mc for c in c0]

    results = {"shape": {"n": args.n, "real": args.real, "batch": args.batch, "depth": args.depth}, "arms": {}}
    base_s = None
    base_ms = None
    try:
        def up(t, dt):
            return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

        for name in [x.strip() for x in args.arms.split(",") if x.strip()]:
            lev_str = ARMS[name]
            if lev_str:
                os.environ["TT_BIO_LEVERS"] = lev_str
            else:
                os.environ.pop("TT_BIO_LEVERS", None)
            t0_build = time.perf_counter()
            trunk = TR.Trunk(
                T.WeightScope(state_nn),
                TR.compute_kernel_config(),
                nlayers=cfg["nlayers"],
                n_heads=cfg["nheads"],
                every_n=cfg["update_pair_repr_every_n"],
                residual_dtype=ttnn.float32,
            )
            masks = TR.trunk_masks(mask, dev, residual_dtype=ttnn.float32)
            s = up(s0, ttnn.float32)
            z = up(z0, trunk.pair_dtype(masks))
            packed = trunk.pack_conds_host(c0, mask, dev, padded=(args.real < args.n))
            if packed is not None:
                conds, cond_packed = [packed[0]], packed[1]
            else:
                conds, cond_packed = [up(c, ttnn.bfloat16) for c in c0], None

            try:
                for _ in range(2):
                    so, zo = trunk(s, z, conds, masks, need_pair=False, cond_packed=cond_packed)
                    ttnn.synchronize_device(dev)
                    ttnn.deallocate(so)
                    ttnn.deallocate(zo)
                walls = []
                s_out_t = None
                for i in range(args.reps):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    so, zo = trunk(s, z, conds, masks, need_pair=False, cond_packed=cond_packed)
                    ttnn.synchronize_device(dev)
                    walls.append(1e3 * (time.perf_counter() - t0))
                    if i == 0:
                        s_out_t = ttnn.to_torch(so).float()
                    ttnn.deallocate(so)
                    ttnn.deallocate(zo)
                med = statistics.median(walls)
                if base_s is None:
                    base_s = s_out_t
                    base_ms = med
                delta_ms = med - base_ms
                entry = {
                    "levers": lev_str,
                    "wall_ms": round(med, 3),
                    "walls": [round(x, 3) for x in walls],
                    "delta_ms": round(delta_ms, 3),
                    "delta_s_per_design_b4": round(delta_ms * 0.015, 4),
                    "diff_vs_base": _diff(s_out_t, base_s),
                    "build_s": round(time.perf_counter() - t0_build, 2),
                }
                results["arms"][name] = entry
                print(f"{name:14s}: {med:7.3f} ms (delta {delta_ms:+7.3f} ms = {delta_ms * 0.015:+.4f} s/d) "
                      f"rel_l2={entry['diff_vs_base']['rel_l2']:.6f} max_abs={entry['diff_vs_base']['max_abs']:.6f}",
                      flush=True)
            except Exception as exc:
                results["arms"][name] = {"levers": lev_str, "error": repr(exc)[:400]}
                print(f"{name:14s}: ERROR {exc!r}", flush=True)
            finally:
                for t in [s, z] + list(conds) + [m for m in masks if m is not None]:
                    if hasattr(t, "is_allocated") and t.is_allocated():
                        ttnn.deallocate(t)
                _free_trunk(trunk, dev)
                # Written per arm, not once at the end: a cell killed at its cap (kernel JIT on a new
                # arm can be minutes) otherwise loses every arm that already measured cleanly.
                Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    finally:
        os.environ.pop("TT_BIO_LEVERS", None)
        T.cleanup()


if __name__ == "__main__":
    main()
