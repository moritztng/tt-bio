"""Cell 3 incremental lever A/B for Wormhole RFD4 pair transition (`pair_swiglu_ws.pair_relu`).

Tests FPU acc_to_dest 1-tile reductions (`WS_PB_SQ1`, `LN_FAST_VAR`, `LN_FAST_MEAN`) and decoupled
LoFi matmuls (`fc1`/`fc3` LoFi while `LN_FIDELITY` and `WS_PB_FID` stay HiFi2/HiFi4), with bf16
vs bfp8 (`WS_ACT8`) activations, against exact current-main baseline and float64 reference.

    TT_VISIBLE_DEVICES=<card> python perf/rfd4/whtrans/opt3_ab.py \
        --weights nvidia/RFD4-Proteina --out opt3.json [--rounds 3] [--inner 6]
"""
import argparse
import json
import sys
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
sys.path.insert(0, str(Path(__file__).resolve().parent))      # opt_ab helpers

import torch  # noqa: E402

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import opt_ab as O  # noqa: E402
import ttnn  # noqa: E402

from tt_bio import pair_swiglu_ws as W  # noqa: E402
from tt_bio.rfd4 import trunk as T  # noqa: E402
from tt_bio.tenstorrent import get_device  # noqa: E402


def main():
    dev = get_device()
    w = O.load_layer0(a.weights)
    w_raw = W.relu_weights(
        w["linear_1.weight"].t().float(), w["linear_1.bias"].float(),
        w["linear_2.weight"].t().float(), w["linear_2.bias"].float(),
        dev, dtype=ttnn.bfloat8_b,
    )
    w_fold = W.relu_weights_folded(
        w["linear_1.weight"].t().float(), w["linear_1.bias"].float(),
        w["linear_2.weight"].t().float(), w["linear_2.bias"].float(),
        w["layer_norm.weight"].float(), w["layer_norm.bias"].float(),
        dev, dtype=ttnn.bfloat8_b,
    )
    up = lambda t: ttnn.from_torch(t.reshape(1, -1).float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    ln = (up(w["layer_norm.weight"]), up(w["layer_norm.bias"]), T.EPS)
    gen_w = torch.Generator().manual_seed(42)
    wt_cpu = (torch.randn(32, 384, generator=gen_w) * 0.05).to(torch.bfloat16)
    wt = ttnn.from_torch(wt_cpu.reshape(1, 1, 32, 384), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    h2 = ttnn.MathFidelity.HiFi2
    lofi = ttnn.MathFidelity.LoFi

    d_s5 = (("WS_WFL", "1"), ("WS_PACK_RELU", "1"), ("LN_BLK", "4"), ("LN_NO_GB", "1"), ("LN_MMRED", "1"))
    d_o1 = d_s5 + (("WS_PB_SQ1", "1"),)
    d_o2 = d_o1 + (("LN_FAST_VAR", "1"),)
    d_o3 = d_o2 + (("LN_FAST_MEAN", "1"),)
    d_o4 = d_o3 + (("WS_ACT8", "1"),)
    d_o5 = d_o3 + (("LN_FIDELITY", "MathFidelity::HiFi2"), ("WS_PB_FID", "MathFidelity::HiFi2"))
    d_o6 = d_o5 + (("WS_ACT8", "1"),)
    d_o7 = d_o3 + (("LN_FIDELITY", "MathFidelity::HiFi4"), ("WS_PB_FID", "MathFidelity::HiFi4"))
    d_o7_act8 = d_o7 + (("WS_ACT8", "1"),)

    arms_352_b4 = [
        ("base_res32_pb2", lambda z: O.run_cfg(z, w_raw, ln, wt, h2, (), use_pb=True, use_res32=True), True),
        ("s5_hifi2", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_s5, use_pb=True, use_res32=False), True),
        ("o1_pb_sq1", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_o1, use_pb=True, use_res32=False), True),
        ("o2_ln_fvar", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_o2, use_pb=True, use_res32=False), True),
        ("o3_ln_fmean", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_o3, use_pb=True, use_res32=False), True),
        ("o4_hifi2_act8", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_o4, use_pb=True, use_res32=False), True),
        ("o5_lofi_bf16", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_o5, use_pb=True, use_res32=False), True),
        ("o6_lofi_act8", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_o6, use_pb=True, use_res32=False), True),
        ("o7_lofi_h4", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_o7, use_pb=True, use_res32=False), True),
        ("o7b_lofi_h4_act8", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_o7_act8, use_pb=True, use_res32=False), True),
        ("o8_nopb_hifi2", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_o3, use_pb=False, use_res32=False), False),
        ("o9_nopb_lofi", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_o5, use_pb=False, use_res32=False), False),
    ]
    arms_352_b1 = [
        ("base_res32_pb2_b1", lambda z: O.run_cfg(z, w_raw, ln, wt, h2, (), use_pb=True, use_res32=True), True),
        ("o3_hifi2_b1", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_o3, use_pb=True, use_res32=False), True),
        ("o5_lofi_bf16_b1", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_o5, use_pb=True, use_res32=False), True),
    ]
    arms_128_b8 = [
        ("base_res32_pb2_128b8", lambda z: O.run_cfg(z, w_raw, ln, wt, h2, (), use_pb=True, use_res32=True), True),
        ("o3_hifi2_128b8", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_o3, use_pb=True, use_res32=False), True),
        ("o5_lofi_bf16_128b8", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_o5, use_pb=True, use_res32=False), True),
    ]

    all_rows = []
    with clocksample.during() as clk:
        all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 352, 4, arms_352_b4, a.rounds, a.inner)
        all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 352, 1, arms_352_b1, a.rounds, a.inner)
        all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 128, 8, arms_128_b8, a.rounds, a.inner)

    out = dict(rows=all_rows, aiclk=clk.summary(), load=clk.load and max(clk.load),
               tree=a.tree, script="perf/rfd4/whtrans/opt3_ab.py")
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("DONE aiclk", clk.summary(), "load", out["load"], flush=True)


if __name__ == "__main__":
    main()
