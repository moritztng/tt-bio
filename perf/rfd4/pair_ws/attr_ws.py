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
import struct
import sys
import time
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
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/: clocksample

import torch  # noqa: E402

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import ttnn  # noqa: E402

from tt_bio import pair_swiglu_ws as W  # noqa: E402
from tt_bio.rfd4 import trunk as T  # noqa: E402
from tt_bio.rfd4.engine import _resolve_weights  # noqa: E402
from tt_bio.tenstorrent import get_device, is_wormhole  # noqa: E402

ROWS = 16384
PREFIX = "nn.pair_update_layers.0.transition_out."


def load_layer0(weights: str):
    from safetensors import safe_open
    p = _resolve_weights(weights) / "model.safetensors"
    f = safe_open(str(p), "pt")
    return {k[len(PREFIX):]: f.get_tensor(k) for k in f.keys() if k.startswith(PREFIX)}


def ref_f64(x_bf16: torch.Tensor, w: dict, wt_bf16: torch.Tensor):
    x64 = x_bf16.double()
    g = lambda k: w[k].double()  # noqa: E731
    h = torch.nn.functional.layer_norm(x64, (x64.shape[-1],), g("layer_norm.weight"), g("layer_norm.bias"), T.EPS)
    h = torch.relu(h @ g("linear_1.weight").t() + g("linear_1.bias"))
    upd = h @ g("linear_2.weight").t() + g("linear_2.bias")
    zp = x64 + upd
    rms = (zp.pow(2).mean(dim=-1, keepdim=True) + T.EPS).rsqrt()
    pb_all = (zp * rms) @ wt_bf16.double().t()
    return upd, zp, pb_all


def pb_defines(n: int, c: int, eps: float, heads: int = 16, n_out: int = 2):
    bits = lambda f: "0x%08x" % struct.unpack("<I", struct.pack("<f", f))[0]  # noqa: E731
    return (("WS_PB", "1"), ("WS_PB_NT", str(n // 32)), ("WS_PB_HO", str(32 // n_out)), ("WS_PB_HV", str(heads)),
            ("WS_PB_INVC", bits(1.0 / c)), ("WS_PB_EPS", bits(float(eps))))


def run_cfg(zb, weights, ln, wt, fid, extra_defines, use_pb: bool = True, use_res32: bool = False):
    w1, b1, w2, b2 = weights
    B, n, _, c = (int(d) for d in zb.padded_shape)
    base = (("WS_RESID", "1"), ("WS_RES32", "1"), ("WS_RES_NOCOPY", "1")) if use_res32 else (("WS_RESID", "1"), ("WS_RES_X", "1"))
    outs = None
    pb_arg = None
    pbd = ()
    if use_pb:
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, 16, n, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                               zb.device(), ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]
        pbd = pb_defines(n, c, T.EPS, 16, 2)
        pb_arg = (wt, outs)
    W._run(zb, w1, w2, fid, base + pbd + tuple(extra_defines), W.SILU_POLY, ln, zb, (b1, b2), pb=pb_arg)
    return outs


def dealloc_outs(outs):
    if outs is not None:
        for t in outs:
            ttnn.deallocate(t)


def bench_shape(dev, w, ln, wt, wt_cpu, n: int, batch: int, arms: list, rounds: int, inner: int):
    gen = torch.Generator().manual_seed(n * 19 + batch)
    z_cpu = (torch.randn(batch, n, n, 384, generator=gen) * 1.5 + 0.2).to(torch.bfloat16)
    z_samp = z_cpu.reshape(-1, 384)[:ROWS]
    ref_upd, ref_zp, ref_pb = ref_f64(z_samp, w, wt_cpu)
    upd_rms = ref_upd.pow(2).mean().sqrt()
    zp_rms = ref_zp.pow(2).mean().sqrt()
    pb_rms = ref_pb.pow(2).mean().sqrt()

    acc = {}
    base_z_bits = None
    for name, fn, has_pb in arms:
        zc = ttnn.from_torch(z_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        outs = fn(zc)
        ttnn.synchronize_device(dev)
        got_t = ttnn.to_torch(zc)
        got_zp = got_t.reshape(-1, 384)[:ROWS].double()
        got_upd = got_zp - z_samp.double()
        e_upd = float(((got_upd - ref_upd).pow(2).mean().sqrt() / upd_rms))
        e_zp = float(((got_zp - ref_zp).pow(2).mean().sqrt() / zp_rms))
        e_pb = None
        if has_pb and outs is not None:
            p0 = ttnn.to_torch(outs[0]).permute(0, 2, 3, 1)
            p1 = ttnn.to_torch(outs[1]).permute(0, 2, 3, 1)
            got_pb = torch.cat([p0, p1], dim=-1).reshape(-1, 32)[:ROWS].double()
            e_pb = float(((got_pb - ref_pb).pow(2).mean().sqrt() / pb_rms))
        bits_eq = None
        if base_z_bits is None:
            base_z_bits = got_t.view(torch.uint16).clone()
            bits_eq = True
        else:
            bits_eq = bool(torch.equal(got_t.view(torch.uint16), base_z_bits))
        acc[name] = (round(e_upd, 6), round(e_zp, 6), None if e_pb is None else round(e_pb, 6), bits_eq)
        dealloc_outs(outs)
        ttnn.deallocate(zc)

    zb = ttnn.from_torch(z_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for name, fn, _ in arms:
        outs = fn(zb)
        ttnn.synchronize_device(dev)
        dealloc_outs(outs)

    per_arm = {name: [] for name, _, _ in arms}
    for _ in range(rounds):
        for name, fn, _ in arms:
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _i in range(inner):
                outs = fn(zb)
                dealloc_outs(outs)
            ttnn.synchronize_device(dev)
            per_arm[name].append(1e3 * (time.perf_counter() - t0) / inner)
    ttnn.deallocate(zb)

    rows = []
    for name, _, _ in arms:
        ts = sorted(per_arm[name])
        med = ts[len(ts) // 2]
        e_upd, e_zp, e_pb, bits_eq = acc[name]
        r = dict(
            name=name, n=n, batch=batch,
            ms=round(med, 4), ms_min=round(ts[0], 4), ms_max=round(ts[-1], 4),
            ms_per_design=round(med / batch, 4),
            s_per_design_1260=round(med / batch * 1.26, 4),
            upd_rel_rms=e_upd, zp_rel_rms=e_zp, pb_rel_rms=e_pb, bits_eq_base=bits_eq,
            samples=[round(x, 4) for x in per_arm[name]],
        )
        rows.append(r)
        print(json.dumps(r), flush=True)
    return rows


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
    w = load_layer0(a.weights)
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
            ("base_hifi2", lambda z: run_cfg(z, w_raw, ln, wt, h2, pb_arch, use_pb=True, use_res32=True), True),
            ("lofi_cur", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_no_pb", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
            ("lofi_no_pb_write", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_WRITE", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_pb_sq", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_SQ", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_pb_p", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_P", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_pb_s", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_PB_S", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_ln", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_LN", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_fc12", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_FC12", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_fc3", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_FC3", "1"),), use_pb=True, use_res32=False), False),
            ("lofi_no_io", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_NO_XREAD", "1"), ("WS_NO_WRITE", "1")), use_pb=True, use_res32=False), False),
            ("lofi_pb_hifi2", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_pbh2 + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_pb_lofi", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_pblo + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_ln_hifi2", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_lnh2 + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_ln_lofi", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_lnlo + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_h2both", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_h2both + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_loboth", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_stagger", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch + (("WS_STAGGER", "1"),), use_pb=True, use_res32=False), True),
            ("lofi_no_wfl", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_nowfl + pb_arch, use_pb=True, use_res32=False), True),
            ("lofi_act8_off", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_noact8 + pb_arch, use_pb=True, use_res32=False), True),
        ]
        if include_extra_pb_pair:
            arms.append(("lofi_pb_pair", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + (("WS_PB_PAIR", "1"),), use_pb=True, use_res32=False), True))
        return arms

    all_rows = []
    with clocksample.during() as clk:
        if a.mode == "wh":
            all_rows += bench_shape(dev, w, ln, wt, wt_cpu, 352, 4,
                                    make_attr_arms(include_extra_pb_pair=True), a.rounds, a.inner)
            all_rows += bench_shape(dev, w, ln, wt, wt_cpu, 128, 8, [
                ("base_hifi2", lambda z: run_cfg(z, w_raw, ln, wt, h2, (), use_pb=True, use_res32=True), True),
                ("lofi_cur", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=True, use_res32=False), True),
                ("lofi_no_pb", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
                ("lofi_pb_pair", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + (("WS_PB_PAIR", "1"),), use_pb=True, use_res32=False), True),
                ("lofi_loboth", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth, use_pb=True, use_res32=False), True),
            ], a.rounds, a.inner)
        else:
            w_f16 = make_w_mixed(w, dev, ttnn.bfloat8_b, ttnn.float16, folded=True)
            w_bf16 = make_w_mixed(w, dev, ttnn.bfloat8_b, ttnn.bfloat16, folded=True)
            d_nopb = tuple(kv for kv in d_lofi if kv[0] not in ("WS_PB_SQ1", "WS_PB_FID"))
            w2_arms = [
                ("nopb_b8_b8_lofi", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_b8_hifi2", lambda z: run_cfg(z, w_fold, ln, wt, h2, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_f16_lofi", lambda z: run_cfg(z, w_f16, ln, wt, lofi, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_f16_hifi2", lambda z: run_cfg(z, w_f16, ln, wt, h2, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_bf16_lofi", lambda z: run_cfg(z, w_bf16, ln, wt, lofi, d_nopb, use_pb=False, use_res32=False), False),
                ("nopb_b8_bf16_hifi2", lambda z: run_cfg(z, w_bf16, ln, wt, h2, d_nopb, use_pb=False, use_res32=False), False),
            ]
            all_rows += bench_shape(dev, w, ln, wt, wt_cpu, 512, 2,
                                    make_attr_arms() + w2_arms, a.rounds, a.inner)
            all_rows += bench_shape(dev, w, ln, wt, wt_cpu, 256, 16, [
                ("base_hifi2", lambda z: run_cfg(z, w_raw, ln, wt, h2, pb_arch, use_pb=True, use_res32=True), True),
                ("lofi_cur", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch, use_pb=True, use_res32=False), True),
                ("lofi_no_pb", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
                ("lofi_loboth", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth + pb_arch, use_pb=True, use_res32=False), True),
            ] + w2_arms, a.rounds, a.inner)
            all_rows += bench_shape(dev, w, ln, wt, wt_cpu, 128, 64, [
                ("base_hifi2", lambda z: run_cfg(z, w_raw, ln, wt, h2, pb_arch, use_pb=True, use_res32=True), True),
                ("lofi_cur", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi + pb_arch, use_pb=True, use_res32=False), True),
                ("lofi_no_pb", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi, use_pb=False, use_res32=False), False),
                ("lofi_loboth", lambda z: run_cfg(z, w_fold, ln, wt, lofi, d_lofi_loboth + pb_arch, use_pb=True, use_res32=False), True),
            ] + w2_arms, a.rounds, a.inner)

    out = dict(mode=a.mode, wh=wh, rows=all_rows, aiclk=clk.summary(), load=clk.load and max(clk.load),
               tree=a.tree, script="perf/rfd4/pair_ws/attr_ws.py")
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("DONE aiclk", clk.summary(), "load", out["load"], flush=True)


if __name__ == "__main__":
    main()
