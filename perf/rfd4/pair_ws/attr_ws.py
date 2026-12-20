"""Standalone attribution and precision sweep for `pair_swiglu_ws.pair_relu` on WH and BH.

Measures:
  - What remains inside `pair_block_lofi` (pb compute vs pb scatter writes, LN, fc1, fc3, unhidden I/O,
    WS_STAGGER, WS_WFL, WS_PB_PAIR, WS_ACT8, LN/PB fidelity).
  - Blackhole `W2` dtype comparison matching `bionemo-ir==0.3.0`'s `fp16` GEMM2 (`F16_WIDTHS=(384,)`)
    against `bfloat8_b` and `bfloat16` (no-`pb` so `bfp8/fp16` fits inside `0.85 * bank` L1 budget).

Usage:
    TT_VISIBLE_DEVICES=<card> python perf/rfd4/pair_ws/attr_ws.py \
        --mode wh --weights nvidia/RFD4-Proteina --out attr_wh.json
    TT_VISIBLE_DEVICES=<card> python perf/rfd4/pair_ws/attr_ws.py \
        --mode bh --weights /home/ttuser/rfd4-bundle --out attr_bh.json
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("wh", "bh"), required=True)
ap.add_argument("--weights", default="nvidia/RFD4-Proteina")
ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--inner", type=int, default=6)
ap.add_argument("--tree", default=str(Path(__file__).resolve().parents[3]))
a = ap.parse_args()
sys.path.insert(0, a.tree)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))            # perf/: clocksample
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "whtrans"))  # opt_ab helpers

import torch  # noqa: E402

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import opt_ab as O  # noqa: E402
import ttnn  # noqa: E402

from tt_bio import pair_swiglu_ws as W  # noqa: E402
from tt_bio.rfd4 import trunk as T  # noqa: E402
from tt_bio.tenstorrent import get_device, is_wormhole  # noqa: E402


def make_w_mixed(w, dev, w1_dt, w2_dt, folded=True):
    w1 = w["linear_1.weight"].t().float()
    b1 = w["linear_1.bias"].float()
    w2 = w["linear_2.weight"].t().float()
    b2 = w["linear_2.bias"].float()
    if folded:
        ln_w = w["layer_norm.weight"].double()
        ln_b = w["layer_norm.bias"].double()
        w1_64 = w1.double()
        w1 = (ln_w.reshape(-1, 1) * w1_64).float()
        b1 = (ln_b @ w1_64 + b1.double()).float()
    if w2_dt == ttnn.float16:
        max_w2 = float(w2.abs().max())
        assert max_w2 <= 32752.0, f"W2 exceeds fp16 guard: {max_w2}"
    up = lambda t, d=ttnn.bfloat16: ttnn.from_torch(t.contiguous(), dtype=d, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    return up(w1, w1_dt), up(b1.reshape(1, -1).expand(32, -1)), up(w2, w2_dt), up(b2.reshape(1, -1).expand(32, -1))


def main():
    dev = get_device()
    wh = is_wormhole()
    print(f"mode={a.mode} is_wormhole={wh} grid={dev.compute_with_storage_grid_size()}", flush=True)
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
    pb_arch = () if a.mode == "wh" else (("WS_PB_PAIR", "1"),)

    d_fast = (("WS_WFL", "1"), ("WS_PACK_RELU", "1"), ("LN_BLK", "4"), ("LN_NO_GB", "1"),
              ("LN_MMRED", "1"), ("WS_PB_SQ1", "1"), ("LN_FAST_VAR", "1"), ("LN_FAST_MEAN", "1"))
    d_lofi = d_fast + (("WS_ACT8", "1"), ("LN_FIDELITY", "MathFidelity::HiFi4"), ("WS_PB_FID", "MathFidelity::HiFi4"))
    d_lofi_nowfl = tuple(kv for kv in d_lofi if kv[0] != "WS_WFL")
    d_lofi_noact8 = tuple(kv for kv in d_lofi if kv[0] != "WS_ACT8")
    d_lofi_pbh2 = tuple((k, "MathFidelity::HiFi2" if k == "WS_PB_FID" else v) for k, v in d_lofi)
    d_lofi_pblo = tuple((k, "MathFidelity::LoFi" if k == "WS_PB_FID" else v) for k, v in d_lofi)
    d_lofi_lnh2 = tuple((k, "MathFidelity::HiFi2" if k == "LN_FIDELITY" else v) for k, v in d_lofi)
    d_lofi_lnlo = tuple((k, "MathFidelity::LoFi" if k == "LN_FIDELITY" else v) for k, v in d_lofi)
    d_lofi_h2both = tuple((k, "MathFidelity::HiFi2" if k in ("LN_FIDELITY", "WS_PB_FID") else v) for k, v in d_lofi)
    d_lofi_loboth = tuple((k, "MathFidelity::LoFi" if k in ("LN_FIDELITY", "WS_PB_FID") else v) for k, v in d_lofi)

    def make_attr_arms(include_extra_pb_pair=False):
        arms = [
            ("base_hifi2", lambda z: O.run_cfg(z, w_raw, ln, wt, h2, pb_arch, use_pb=True, use_res32=True), True),
            ("lofi_cur", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_no_pb", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
            ("lofi_no_pb_write", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_WRITE", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_pb_sq", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_SQ", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_pb_p", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_P", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_pb_s", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_S", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_ln", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_LN", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_fc12", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_FC12", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_fc3", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_FC3", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_io", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_XREAD", "1"), ("WS_NO_WRITE", "1")), use_pb=True, use_res32=False), False),
            ("lofi_pb_hifi2", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_pbh2 + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_pb_lofi", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_pblo + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_ln_hifi2", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_lnh2 + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_ln_lofi", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_lnlo + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_h2both", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_h2both + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_loboth", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_stagger", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_STAGGER", "1"),), use_pb=True, use_res32=False), True),
            ("lofi_no_wfl", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_nowfl + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_act8_off", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_noact8 + pb_arch, use_pb=True, use_res32=False), True),
        ]
        if include_extra_pb_pair:
            arms.append(("lofi_pb_pair", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + (("WS_PB_PAIR", "1"),), use_pb=True, use_res32=False), True))
        return arms

    all_rows = []
    with clocksample.during() as clk:
        if a.mode == "wh":
            all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 352, 4,
                                      make_attr_arms(include_extra_pb_pair=True), a.rounds, a.inner)
            all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 128, 8, [
                ("base_hifi2", lambda z: O.run_cfg(z, w_raw, ln, wt, h2, (), use_pb=True, use_res32=True), True),
                ("lofi_cur", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=True, use_res32=False), True),
                ("lofi_no_pb", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
                ("lofi_pb_pair", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + (("WS_PB_PAIR", "1"),), use_pb=True, use_res32=False), True),
                ("lofi_loboth", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth, use_pb=True, use_res32=False), True),
            ], a.rounds, a.inner)
        else:
            # Check exact BH L1 bytes + throughput for bfp8/fp16/bf16 W2 (no-pb fits 1186 KiB <= 1213 KiB)
            w_f16 = make_w_mixed(w, dev, ttnn.bfloat8_b, ttnn.float16, folded=True)
            w_bf16 = make_w_mixed(w, dev, ttnn.bfloat8_b, ttnn.bfloat16, folded=True)
            d_nopb = tuple(kv for kv in d_lofi if kv[0] not in ("WS_PB_SQ1", "WS_PB_FID"))
            w2_arms = [
                ("nopb_b8_b8_lofi", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_b8_hifi2", lambda z: O.run_cfg(z, w_fold, ln, wt, h2, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_f16_lofi", lambda z: O.run_cfg(z, w_f16, ln, wt, lofi, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_f16_hifi2", lambda z: O.run_cfg(z, w_f16, ln, wt, h2, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_bf16_lofi", lambda z: O.run_cfg(z, w_bf16, ln, wt, lofi, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_bf16_hifi2", lambda z: O.run_cfg(z, w_bf16, ln, wt, h2, d_nopb, use_pb=False, use_res32=False), False),
            ]
            all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 512, 2,
                                      make_attr_arms() + w2_arms, a.rounds, a.inner)
            all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 256, 16, [
                ("base_hifi2", lambda z: O.run_cfg(z, w_raw, ln, wt, h2, pb_arch, use_pb=True, use_res32=True), True),
                ("lofi_cur", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch, use_pb=True, use_res32=False), True),
                ("lofi_no_pb", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
                ("lofi_loboth", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth + pb_arch, use_pb=True, use_res32=False), True),
            ] + w2_arms, a.rounds, a.inner)
            all_rows += O.bench_shape(dev, w, w_raw, w_fold, ln, wt, wt_cpu, 128, 64, [
                ("base_hifi2", lambda z: O.run_cfg(z, w_raw, ln, wt, h2, pb_arch, use_pb=True, use_res32=True), True),
                ("lofi_cur", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch, use_pb=True, use_res32=False), True),
                ("lofi_no_pb", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
                ("lofi_loboth", lambda z: O.run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth + pb_arch, use_pb=True, use_res32=False), True),
            ] + w2_arms, a.rounds, a.inner)

    out = dict(mode=a.mode, wh=wh, rows=all_rows, aiclk=clk.summary(), load=clk.load and max(clk.load),
               tree=a.tree, script="perf/rfd4/pair_ws/attr_ws.py")
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("DONE aiclk", clk.summary(), "load", out["load"], flush=True)


if __name__ == "__main__":
    main()
