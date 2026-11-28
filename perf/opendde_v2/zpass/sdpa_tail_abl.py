#!/usr/bin/env python3
"""Stage ablation for `triatt_sdpa_tail` (isolates SDPA, DRAM, gate, barriers, mcast, Wo matmul, RNE)."""
import argparse, json, math, os, statistics, threading, time
from pathlib import Path
import torch

os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "ERROR")
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import ttnn
from tt_bio import opendde, tenstorrent as TT, triatt_sdpa, triatt_qkv, triatt_sdpa_tail as ST


def _read_aiclk(card: int) -> int | None:
    for p in sorted(Path("/sys/class/tenstorrent").glob(f"tenstorrent!{card}/tt_aiclk")):
        try:
            return int(p.read_text().strip())
        except Exception:
            pass
    return None


def _time(card: int, fn, reps: int):
    clks = []
    stop = threading.Event()
    def poll():
        while not stop.is_set():
            v = _read_aiclk(card)
            if v is not None:
                clks.append(v)
            time.sleep(0.02)
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ttnn.synchronize_device(TT.get_device())
        ts.append((time.perf_counter() - t0) * 1e3)
    stop.set()
    th.join(timeout=1.0)
    return round(statistics.median(ts), 3), round(min(ts), 3), (statistics.median(clks) if clks else None)


def _to_tt(t: torch.Tensor, dev):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def run_size(S: int, reps: int, card: int, dev, zt: bool = False):
    H, DH, C = 16, 32, 512
    scale = 1.0 / math.sqrt(DH)
    torch.manual_seed(1000 + S)
    q_p = torch.randn(S, H, S + 32, DH, dtype=torch.bfloat16) * 0.5
    k_p = torch.randn(S, H, S + 32, DH, dtype=torch.bfloat16) * 0.5
    v_p = torch.randn(S, H, S + 32, DH, dtype=torch.bfloat16) * 0.5
    g_p = torch.randn(S, H, S + 32, DH, dtype=torch.bfloat16) * 0.5
    bias_h = torch.randn(1, H, S, S, dtype=torch.bfloat16) * 0.5
    wo_h = torch.randn(C, C, dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    z_h = torch.randn(1, S, S, C, dtype=torch.bfloat16)

    q_d, k_d, v_d, g_d = _to_tt(q_p, dev), _to_tt(k_p, dev), _to_tt(v_p, dev), _to_tt(g_p, dev)
    b_d, wo_d = _to_tt(bias_h, dev), _to_tt(wo_h, dev)
    z_src, z_out = _to_tt(z_h, dev), _to_tt(torch.zeros_like(z_h), dev)

    q_chunk_base = 192 if S == 1024 else S
    ckc_fp32 = (ttnn.MathFidelity.HiFi2, True, True, False)
    ckc_tail = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)

    def sdpa_only():
        o = triatt_sdpa.sdpa(q_d, k_d, v_d, b_d, scale, q_chunk_base, S,
                             ckc_default=ckc_fp32, padded_mask=(S % q_chunk_base != 0), rows=S)
        ttnn.deallocate(o)

    def base_pair():
        o = triatt_sdpa.sdpa(q_d, k_d, v_d, b_d, scale, q_chunk_base, S,
                             ckc_default=None, padded_mask=(S % q_chunk_base != 0), rows=S)
        triatt_qkv.gated_out_proj(o, g_d, wo_d, ckc_tail, resid=z_out)
        ttnn.deallocate(o)

    def make_abl(abl: int, out_t: bool = False, zt_r: int = 0):
        def fn():
            ST.TAIL_ABL, ST.ZT_R_OVERRIDE = abl, zt_r
            res = ST.sdpa_tail(q_d, k_d, v_d, b_d, g_d, wo_d, z_src, z_out, scale, rows=S, out_t=out_t)
            assert res is not None
        return fn

    arms = [
        ("sdpa_fp32_only", sdpa_only),
        ("base_pair", base_pair),
        ("abl15_pure_sdpa", make_abl(15)),
        ("abl7_plus_zdram", make_abl(7)),
        ("abl3_plus_gate", make_abl(3)),
        ("abl17_plus_bar", make_abl(17)),
        ("abl1_plus_mcast", make_abl(1)),
        ("abl34_plus_mm", make_abl(34)),
        ("abl2_plus_mm_rne", make_abl(2)),
        ("abl0_full", make_abl(0)),
    ]
    if zt:  # where the z^T output's cost over plain sits: L1 transpose copy (128) vs DRAM packets (64)
        arms = [
            ("abl0_plain", make_abl(0)),
            ("zt_abl192_no_copy_no_write", make_abl(192, True)),
            ("zt_abl64_copy_only", make_abl(64, True)),
            ("zt_abl128_write_only", make_abl(128, True)),
            ("zt_abl256_spread_invalid", make_abl(256, True)),
            ("zt_r8_abl256_spread_invalid", make_abl(256, True, 8)),
            ("zt_r8_abl0_full", make_abl(0, True, 8)),
            ("zt_abl0_full", make_abl(0, True)),
        ]
    # Warmup all arms
    for _name, fn in arms:
        fn()
        ttnn.synchronize_device(dev)

    out = {"S": S, "zt": zt, "reps": reps, "arms": {}}
    for name, fn in arms:
        med, mn, clk = _time(card, fn, reps)
        out["arms"][name] = {"med_ms": med, "min_ms": mn, "aiclk": clk}

    ST.TAIL_ABL = ST.ZT_R_OVERRIDE = 0
    for t in (q_d, k_d, v_d, g_d, b_d, wo_d, z_src, z_out):
        ttnn.deallocate(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="256,512,1024")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--zt", action="store_true", help="z^T output arms instead of the plain stage arms")
    args = ap.parse_args()
    card = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    dev = TT.get_device()
    levers = TT.model_levers(opendde.BH_NORMAL_LEVERS)
    with TT.lever_scope(levers):
        for s_str in args.sizes.split(","):
            rec = run_size(int(s_str), args.reps, card, dev, args.zt)
            print(json.dumps(rec), flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
