"""Attribution benchmark for Wormhole RFD4 pair transition (`pair_swiglu_ws.pair_relu`).

Reproduces the standalone `trfid352` baseline (`resid=None, pb=None`, b1) and decomposes the gap
to the in-trunk b4 call (`resid=z, pb=(wt, eps, 16, 2)`) plus stage ablations (`WS_NO_LN`,
`WS_NO_FC3`, `WS_NO_RES`, `WS_NO_XREAD+WS_NO_WRITE`), `rms_pair_bias` standalone, `LoFi`, and
128 b8 on one Wormhole chip with AICLK sampled during the run.

    TT_VISIBLE_DEVICES=<card> python perf/rfd4/whtrans/attr.py \
        --weights nvidia/RFD4-Proteina --out out.json [--rounds 3] [--inner 6]
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="nvidia/RFD4-Proteina")
ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--inner", type=int, default=6)
ap.add_argument("--tree", default=str(Path(__file__).resolve().parents[3]))
a = ap.parse_args()
sys.path.insert(0, a.tree)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/: clocksample

import torch  # noqa: E402

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import ttnn  # noqa: E402

from tt_bio import dit_pair_bias as DPB  # noqa: E402
from tt_bio import pair_swiglu_ws as W  # noqa: E402
from tt_bio.rfd4 import trunk as T  # noqa: E402
from tt_bio.rfd4.engine import _resolve_weights  # noqa: E402
from tt_bio.tenstorrent import get_device  # noqa: E402

ROWS = 16384
PREFIX = "nn.pair_update_layers.0.transition_out."


def load_layer0(weights: str):
    from safetensors import safe_open
    p = _resolve_weights(weights) / "model.safetensors"
    f = safe_open(str(p), "pt")
    return {k[len(PREFIX):]: f.get_tensor(k) for k in f.keys() if k.startswith(PREFIX)}


def ref_transition(x_bf16: torch.Tensor, w: dict, resid: bool):
    x64 = x_bf16.double()
    g = lambda k: w[k].double()  # noqa: E731
    h = torch.nn.functional.layer_norm(x64, (x64.shape[-1],), g("layer_norm.weight"), g("layer_norm.bias"), T.EPS)
    h = torch.relu(h @ g("linear_1.weight").t() + g("linear_1.bias"))
    y = h @ g("linear_2.weight").t() + g("linear_2.bias")
    return x64 + y if resid else y


def run_ablation_plain(zb, w1, b1, w2, b2, ln, fid, extra_defines):
    return W._run(zb, w1, w2, fid, tuple(extra_defines), W.SILU_POLY, ln, None, (b1, b2))


def run_ablation_res(zb, w1, b1, w2, b2, ln, fid, extra_defines):
    base = (("WS_RESID", "1"), ("WS_RES32", "1"), ("WS_RES_NOCOPY", "1"))
    W._run(zb, w1, w2, fid, base + tuple(extra_defines), W.SILU_POLY, ln, zb, (b1, b2))
    return None


def run_ablation_res_pb2(zb, w1, b1, w2, b2, ln, wt, fid, extra_defines):
    bits = lambda f: "0x%08x" % struct.unpack("<I", struct.pack("<f", f))[0]  # noqa: E731
    B, n = int(zb.padded_shape[0]), int(zb.padded_shape[1])
    outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, 16, n, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                           zb.device(), ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]
    pbd = (("WS_PB", "1"), ("WS_PB_NT", str(n // 32)), ("WS_PB_HO", "16"), ("WS_PB_HV", "16"),
           ("WS_PB_INVC", bits(1.0 / int(zb.padded_shape[-1]))), ("WS_PB_EPS", bits(float(T.EPS))))
    base = (("WS_RESID", "1"), ("WS_RES32", "1"), ("WS_RES_NOCOPY", "1")) + pbd
    W._run(zb, w1, w2, fid, base + tuple(extra_defines), W.SILU_POLY, ln, zb, (b1, b2), pb=(wt, outs))
    return outs


def dealloc_ret(ret, keep):
    if ret is None:
        return
    if isinstance(ret, (list, tuple)):
        for x in ret:
            dealloc_ret(x, keep)
    elif ret is not keep:
        ttnn.deallocate(ret)


def bench_group(dev, w, w1, b1, w2, b2, ln, wt, n: int, batch: int, arms: list, rounds: int, inner: int):
    gen = torch.Generator().manual_seed(n * 17 + batch)
    z_cpu = (torch.randn(batch, n, n, 384, generator=gen) * 1.5 + 0.2).to(torch.bfloat16)
    x_sample = z_cpu.reshape(-1, 384)[:ROWS]
    ref_nores = ref_transition(x_sample, w, resid=False)
    ref_res = ref_transition(x_sample, w, resid=True)

    zb = ttnn.from_torch(z_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # Accuracy pass on a clean copy for real (non-ablation) arms
    acc = {}
    for name, fn, check_mode in arms:
        if check_mode is None:
            continue
        zc = ttnn.from_torch(z_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ret = fn(zc)
        ttnn.synchronize_device(dev)
        out_t = ret if not isinstance(ret, tuple) else ret[0]
        got = ttnn.to_torch(out_t).reshape(-1, 384)[:ROWS].double()
        ref = ref_res if check_mode == "res" else ref_nores
        err = float(((got - ref).pow(2).mean() / ref.pow(2).mean()).sqrt())
        acc[name] = round(err, 6)
        dealloc_ret(ret, zc)
        ttnn.deallocate(zc)

    # Warmup every arm once before interleaved timing
    for name, fn, _ in arms:
        ret = fn(zb)
        ttnn.synchronize_device(dev)
        dealloc_ret(ret, zb)

    # Interleaved timed rounds
    per_arm = {name: [] for name, _, _ in arms}
    for _ in range(rounds):
        for name, fn, _ in arms:
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _i in range(inner):
                ret = fn(zb)
                dealloc_ret(ret, zb)
            ttnn.synchronize_device(dev)
            dt_ms = 1e3 * (time.perf_counter() - t0) / inner
            per_arm[name].append(dt_ms)

    ttnn.deallocate(zb)
    rows = []
    for name, _, _ in arms:
        ts = sorted(per_arm[name])
        med = ts[len(ts) // 2]
        r = dict(
            name=name, n=n, batch=batch,
            ms=round(med, 4), ms_min=round(ts[0], 4), ms_max=round(ts[-1], 4),
            ms_per_design=round(med / batch, 4),
            s_per_design_1260=round(med / batch * 1.26, 4),
            rel_rms_vs_f64=acc.get(name),
            samples=[round(x, 4) for x in per_arm[name]],
        )
        rows.append(r)
        print(json.dumps(r), flush=True)
    return rows


def main():
    dev = get_device()
    w = load_layer0(a.weights)
    w1, b1, w2, b2 = W.relu_weights(
        w["linear_1.weight"].t().float(), w["linear_1.bias"].float(),
        w["linear_2.weight"].t().float(), w["linear_2.bias"].float(),
        dev, dtype=ttnn.bfloat8_b,
    )
    up = lambda t: ttnn.from_torch(t.reshape(1, -1).float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    ln = (up(w["layer_norm.weight"]), up(w["layer_norm.bias"]), T.EPS)
    gen_w = torch.Generator().manual_seed(42)
    wt = ttnn.from_torch((torch.randn(1, 1, 32, 384, generator=gen_w) * 0.05).to(torch.bfloat16),
                         dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    h2 = ttnn.MathFidelity.HiFi2
    lofi = ttnn.MathFidelity.LoFi
    h4 = ttnn.MathFidelity.HiFi4

    arms_352_b1 = [
        ("plain_hifi2_b1", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln), "nores"),
        ("res_hifi2_b1", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln, resid=z), "res"),
        ("res_pb2_hifi2_b1", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln, resid=z, pb=(wt, T.EPS, 16, 2)), "res"),
    ]
    arms_352_b4 = [
        ("plain_hifi2_b4", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln), "nores"),
        ("res_hifi2_b4", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln, resid=z), "res"),
        ("res_pb2_hifi2_b4", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln, resid=z, pb=(wt, T.EPS, 16, 2)), "res"),
        ("res_pb1_hifi2_b4", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln, resid=z, pb=(wt, T.EPS, 16, 1)), "res"),
        ("rms_pb2_hifi4_b4", lambda z: DPB.rms_pair_bias(z, wt, T.EPS, 16, 2, fidelity=h4), None),
        ("plain_lofi_b4", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=lofi, ln=ln), "nores"),
        ("res_pb2_lofi_b4", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=lofi, ln=ln, resid=z, pb=(wt, T.EPS, 16, 2)), "res"),
        # Stage ablations at b4 HiFi2
        ("plain_no_ln_b4", lambda z: run_ablation_plain(z, w1, b1, w2, b2, ln, h2, (("WS_NO_LN", "1"),)), None),
        ("plain_no_fc3_b4", lambda z: run_ablation_plain(z, w1, b1, w2, b2, ln, h2, (("WS_NO_FC3", "1"),)), None),
        ("plain_no_io_b4", lambda z: run_ablation_plain(z, w1, b1, w2, b2, ln, h2, (("WS_NO_XREAD", "1"), ("WS_NO_WRITE", "1"))), None),
        ("res_no_resrd_b4", lambda z: run_ablation_res(z, w1, b1, w2, b2, ln, h2, (("WS_NO_RES", "1"),)), None),
        ("res_no_fc3_b4", lambda z: run_ablation_res(z, w1, b1, w2, b2, ln, h2, (("WS_NO_FC3", "1"),)), None),
        ("res_no_io_b4", lambda z: run_ablation_res(z, w1, b1, w2, b2, ln, h2, (("WS_NO_XREAD", "1"), ("WS_NO_RES", "1"), ("WS_NO_WRITE", "1"))), None),
        ("res_pb2_no_io_b4", lambda z: run_ablation_res_pb2(z, w1, b1, w2, b2, ln, wt, h2, (("WS_NO_XREAD", "1"), ("WS_NO_RES", "1"), ("WS_NO_WRITE", "1"))), None),
    ]
    arms_128_b8 = [
        ("plain_hifi2_128b8", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln), "nores"),
        ("res_hifi2_128b8", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln, resid=z), "res"),
        ("res_pb2_hifi2_128b8", lambda z: W.pair_relu(z, w1, b1, w2, b2, fidelity=h2, ln=ln, resid=z, pb=(wt, T.EPS, 16, 2)), "res"),
    ]

    all_rows = []
    with clocksample.during() as clk:
        all_rows += bench_group(dev, w, w1, b1, w2, b2, ln, wt, 352, 1, arms_352_b1, a.rounds, a.inner)
        all_rows += bench_group(dev, w, w1, b1, w2, b2, ln, wt, 352, 4, arms_352_b4, a.rounds, a.inner)
        all_rows += bench_group(dev, w, w1, b1, w2, b2, ln, wt, 128, 8, arms_128_b8, a.rounds, a.inner)

    out = dict(rows=all_rows, aiclk=clk.summary(), load=clk.load and max(clk.load),
               tree=a.tree, script="perf/rfd4/whtrans/attr.py")
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("DONE aiclk", clk.summary(), "load", out["load"], flush=True)


if __name__ == "__main__":
    main()
