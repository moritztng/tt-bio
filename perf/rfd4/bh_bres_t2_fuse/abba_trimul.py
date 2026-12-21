"""End-to-end TriangleMultiplication ABBA benchmark on Blackhole (p300c).

Compares stock BH_NORMAL_LEVERS (leg A: T1 + bmm_res + t2pk) vs
BH_NORMAL_LEVERS | {"trimul_bres_t2_fuse"} (leg B: T1 + fused bres_t2_fuse).
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch
import ttnn
from tt_bio import tenstorrent as T
from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS, compute_kernel_config


def sample_aiclk(card: int) -> int:
    for p in sorted(glob.glob("/sys/class/tenstorrent/tenstorrent*/tt_aiclk")):
        idx = p.split("tenstorrent!")[-1].split("/")[0] if "tenstorrent!" in p else p.split("tenstorrent")[-1].split("/")[0]
        if idx == str(card):
            try:
                return int(Path(p).read_text().strip())
            except Exception:
                pass
    paths = sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk"))
    if card < len(paths):
        try:
            return int(Path(paths[card]).read_text().strip())
        except Exception:
            pass
    return 0


def make_sd(c_z: int = 384, hidden: int = 256, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    scale = 0.02
    return {
        "norm_in.weight": torch.ones(c_z),
        "norm_in.bias": torch.zeros(c_z),
        "norm_out.weight": torch.ones(hidden),
        "norm_out.bias": torch.zeros(hidden),
        "g_in.weight": torch.randn(2 * hidden, c_z, generator=g) * scale,
        "p_in.weight": torch.randn(2 * hidden, c_z, generator=g) * scale,
        "g_out.weight": torch.randn(c_z, c_z, generator=g) * scale,
        "p_out.weight": torch.randn(c_z, hidden, generator=g) * scale,
    }


class WeightsWrap:
    def __init__(self, data: dict):
        self.data = data

    def __getitem__(self, k):
        return self.data[k]

    def __contains__(self, k):
        return k in self.data


def run_leg(tri, z0, dev, levers, reps: int, card: int):
    with T.levers(levers):
        T.BRES_T2_FUSE_STATS[0] = 0
        T.BRES_T2_FUSE_STATS[1] = 0
        z = ttnn.clone(z0, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat8_b)
        # Warmup
        out = tri(z, None, stream32=z)
        ttnn.synchronize_device(dev)
        hits_w, dec_w = T.BRES_T2_FUSE_STATS[0], T.BRES_T2_FUSE_STATS[1]
        ttnn.deallocate(out)

        times = []
        clks = []
        for _ in range(reps):
            z = ttnn.clone(z0, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat8_b)
            ttnn.synchronize_device(dev)
            c0 = sample_aiclk(card)
            t0 = time.perf_counter()
            out = tri(z, None, stream32=z)
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            c1 = sample_aiclk(card)
            times.append((t1 - t0) * 1000.0)
            clks.append((c0, c1))
            ttnn.deallocate(out)
    return {
        "ms": round(statistics.median(times), 4),
        "times": [round(x, 4) for x in times],
        "aiclk_min": min(min(c) for c in clks) if clks else 0,
        "aiclk_med": int(statistics.median([c[0] for c in clks] + [c[1] for c in clks])) if clks else 0,
        "hits": hits_w,
        "declines": dec_w,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", type=int, default=3)
    ap.add_argument("--shape", required=True, help="SxB e.g. 256x32 or 128x128")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    s, b = map(int, args.shape.lower().split("x"))
    c_z, hidden = 384, 256
    dev = T.get_device()
    ckc = T.trunk_compute_kernel_config(compute_kernel_config())

    tri_out = T.TriangleMultiplication(ending=False, state_dict=make_sd(c_z, hidden, 1), compute_kernel_config=ckc)
    tri_in = T.TriangleMultiplication(ending=True, state_dict=make_sd(c_z, hidden, 2), compute_kernel_config=ckc)

    torch.manual_seed(0)
    z_host = torch.randn(b, s, s, c_z, dtype=torch.float32) * 0.5
    z0 = ttnn.from_torch(z_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    base = frozenset(BH_NORMAL_LEVERS)
    fused = base | {"trimul_bres_t2_fuse"}

    results = {"shape": args.shape, "card": args.card, "legs": {}}
    order = [("A", base), ("B", fused), ("B", fused), ("A", base), ("A", base), ("B", fused)]
    for name, tri in [("tri_out", tri_out), ("tri_in", tri_in)]:
        legs = []
        for idx, (lbl, levs) in enumerate(order):
            r = run_leg(tri, z0, dev, levs, args.reps, args.card)
            r["leg"] = lbl
            r["pair"] = idx // 2
            legs.append(r)
            print(f"{name} {args.shape} p{r['pair']} {lbl}: {r['ms']:.4f} ms (aiclk {r['aiclk_med']}, min {r['aiclk_min']}, hits={r['hits']}, dec={r['declines']})", flush=True)
        a_med = statistics.median([x["ms"] for x in legs if x["leg"] == "A"])
        b_med = statistics.median([x["ms"] for x in legs if x["leg"] == "B"])
        results["legs"][name] = {
            "runs": legs,
            "A_med_ms": round(a_med, 4),
            "B_med_ms": round(b_med, 4),
            "delta_ms": round(b_med - a_med, 4),
            "pct": round(100.0 * (a_med - b_med) / a_med, 2),
        }
        print(f"SUMMARY {name} {args.shape}: A={a_med:.4f} ms, B={b_med:.4f} ms, delta={b_med - a_med:+.4f} ms ({100.0*(a_med-b_med)/a_med:+.2f}%)", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
