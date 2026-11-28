#!/usr/bin/env python3
"""Module A/B + float64 parity check for `triatt_sdpa_tail` at OpenDDE-v2 c_z 512 (256 / 512 / 1024).

Compares:
  base      : served triatt_sdpa.sdpa (bf16 DST) + triatt_qkv.gated_out_proj (plain OR start+end z^T pair)
  sdpa_fp32 : triatt_sdpa.sdpa with fp32_dest_acc=True + gated_out_proj (isolates fp32_dest_acc cost)
  tail      : triatt_sdpa_tail.sdpa_tail (fused SDPA + 16-head all-gather + Wo + exact RNE + plain or z^T)

Records median/min ms, float64 rel_rms & max_abs (on both base and tail), and in-call AICLK.
"""
import argparse, json, math, os, statistics, sys, threading, time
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
    p = Path(f"/sys/class/tenstorrent/tenstorrent!{card}/tt_aiclk")
    if p.exists():
        try:
            return int(p.read_text().strip())
        except Exception:
            pass
    return None


def _sample_clock(card: int, fn, reps: int):
    clks = []
    stop = threading.Event()
    def poller():
        while not stop.is_set():
            v = _read_aiclk(card)
            if v is not None:
                clks.append(v)
            time.sleep(0.02)
    th = threading.Thread(target=poller, daemon=True)
    th.start()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ttnn.synchronize_device(TT.get_device())
        times.append((time.perf_counter() - t0) * 1e3)
    stop.set()
    th.join(timeout=1.0)
    return times, clks


def _f64_ref(q_t, k_t, v_t, bias_t, g_t, wo_t, z_t, scale: float, out_t: bool):
    # q,k,v,g: [B, 16, S, 32] (unpitched), bias: [1, 16, S, S], wo: [512, 512], z: [1, B, S, 512]
    q = q_t.double()
    k = k_t.double()
    v = v_t.double()
    b = bias_t.double()  # already pre-scaled by sqrt(32) as triatt_sdpa expects!
    g = g_t.double()
    wo = wo_t.double()
    z = z_t.double().squeeze(0)  # [B, S, 512]
    # triatt_sdpa computes exp((Q @ K^T + mask) * scale)
    scores = (torch.matmul(q, k.transpose(-2, -1)) + b) * scale
    probs = torch.softmax(scores, dim=-1)
    o = torch.matmul(probs, v)                 # [B, 16, S, 32]
    y = o * torch.sigmoid(g)                   # [B, 16, S, 32]
    y_flat = y.permute(0, 2, 1, 3).reshape(q.shape[0], q.shape[2], 512)
    u = torch.matmul(y_flat, wo)
    res = z + u
    if out_t:
        res = res.transpose(0, 1).contiguous()
    return res.unsqueeze(0)


def _metrics(got_t: torch.Tensor, ref_f64: torch.Tensor):
    got = got_t.double()
    diff = got - ref_f64
    rel_rms = float(torch.linalg.norm(diff) / max(float(torch.linalg.norm(ref_f64)), 1e-12))
    max_abs = float(diff.abs().max())
    finite = bool(torch.isfinite(got).all())
    return {"rel_rms": round(rel_rms, 6), "max_abs": round(max_abs, 5), "finite": finite}


def _to_tt(t: torch.Tensor, dev):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def run_size(S: int, reps: int, card: int, out_t: bool, dev, zt_r: int = 0, k_buf: int = 0,
             tag: str = "", ckc_tail_override=None, zout_reader: int = -1, pack_gate: bool = True):
    H, DH, C = 16, 32, 512
    scale = 1.0 / math.sqrt(DH)
    torch.manual_seed(1000 + S)
    # Realistic trunk-like magnitudes
    q_u = torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.5
    k_u = torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.5
    v_u = torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.5
    g_u = torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.5
    # Head-pitched [S, 16, S+32, 32]
    pad = torch.zeros(S, H, 32, DH, dtype=torch.bfloat16)
    q_p = torch.cat([q_u, pad], dim=2)
    k_p = torch.cat([k_u, pad], dim=2)
    v_p = torch.cat([v_u, pad], dim=2)
    g_p = torch.cat([g_u, pad], dim=2)
    bias_h = torch.randn(1, H, S, S, dtype=torch.bfloat16) * 0.5
    wo_h = torch.randn(C, C, dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    z_h = torch.randn(1, S, S, C, dtype=torch.bfloat16) * 1.0

    # Float64 reference on first 32 batch rows (fast on CPU, covers >1 tile row + R=8 blocks)
    check_rows = min(S, 32)
    ref_part = _f64_ref(q_u[:check_rows], k_u[:check_rows], v_u[:check_rows],
                        bias_h, g_u[:check_rows], wo_h, z_h[:, :check_rows], scale, out_t=False)

    q_d = _to_tt(q_p, dev)
    k_d = _to_tt(k_p, dev)
    v_d = _to_tt(v_p, dev)
    g_d = _to_tt(g_p, dev)
    b_d = _to_tt(bias_h, dev)
    wo_d = _to_tt(wo_h, dev)
    z_src = _to_tt(z_h, dev)
    z_work = _to_tt(z_h, dev)
    z_out = _to_tt(torch.zeros_like(z_h), dev)

    ckc_tail = TT._ckc_hifi3_fp32() if hasattr(TT, "_ckc_hifi3_fp32") else ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    q_chunk_base = 192 if S == 1024 else S
    k_chunk_base = S

    def run_base(fp32_sdpa=False, need_out=False):
        ckc_s = (ttnn.MathFidelity.HiFi2, True, True, False) if fp32_sdpa else None
        o = triatt_sdpa.sdpa(q_d, k_d, v_d, b_d, scale, q_chunk_base, k_chunk_base,
                             ckc_default=ckc_s, padded_mask=(S % q_chunk_base != 0), rows=S)
        assert o is not None, f"triatt_sdpa.sdpa declined S={S} q={q_chunk_base} k={k_chunk_base}"
        out_ref = None
        if out_t:
            res = triatt_qkv.gated_out_proj(o, g_d, wo_d, ckc_tail, resid=z_work, out_t=z_out)
            if res is None:
                # S < TAIL_ZT_MIN_S (256): baseline runs plain tail + _pair_transpose
                res = triatt_qkv.gated_out_proj(o, g_d, wo_d, ckc_tail, resid=z_work)
                assert res is not None, f"gated_out_proj declined S={S}"
                zt = TT._pair_transpose(z_work, ttnn.DRAM_MEMORY_CONFIG)
                if need_out:
                    out_ref = zt
                else:
                    ttnn.deallocate(zt)
            elif need_out:
                out_ref = z_out
        else:
            res = triatt_qkv.gated_out_proj(o, g_d, wo_d, ckc_tail, resid=z_work)
            assert res is not None, f"gated_out_proj declined S={S} out_t={out_t}"
            if need_out:
                out_ref = z_work
        ttnn.deallocate(o)
        return out_ref

    ST.ZT_R_OVERRIDE = zt_r
    ST.K_BUF_OVERRIDE = k_buf
    ST.ZOUT_READER_OVERRIDE = zout_reader
    ST.GATE_PACK_THREAD_EN = pack_gate

    def run_tail():
        res = ST.sdpa_tail(q_d, k_d, v_d, b_d, g_d, wo_d, z_src, z_out, scale, rows=S,
                           out_t=out_t, ckc=ckc_tail_override)
        assert res is not None

    # Correctness check (single fresh run of base and tail against f64)
    ttnn.copy(z_src, z_work)
    ttnn.synchronize_device(dev)
    base_t = run_base(fp32_sdpa=False, need_out=True)
    ttnn.synchronize_device(dev)
    base_got = ttnn.to_torch(base_t).float()
    if base_t is not z_work and base_t is not z_out:
        ttnn.deallocate(base_t)
    if out_t:
        base_chk = base_got[:, :, :check_rows, :].transpose(1, 2)
    else:
        base_chk = base_got[:, :check_rows, :, :]
    m_base = _metrics(base_chk, ref_part)

    run_tail()
    ttnn.synchronize_device(dev)
    tail_got = ttnn.to_torch(z_out).float()
    # Verify cached ProgramDescriptor address-rebind path against a fresh output buffer
    z_out2 = _to_tt(torch.zeros_like(z_h), dev)
    res2 = ST.sdpa_tail(q_d, k_d, v_d, b_d, g_d, wo_d, z_src, z_out2, scale, rows=S,
                        out_t=out_t, ckc=ckc_tail_override)
    assert res2 is not None
    ttnn.synchronize_device(dev)
    rebind_eq = bool(torch.equal(tail_got, ttnn.to_torch(z_out2).float()))
    ttnn.deallocate(z_out2)
    if out_t:
        tail_chk = tail_got[:, :, :check_rows, :].transpose(1, 2)
    else:
        tail_chk = tail_got[:, :check_rows, :, :]
    m_tail = _metrics(tail_chk, ref_part)
    m_tail["rebind_eq"] = rebind_eq

    # Also check full-tensor agreement between base and tail (including last chunk & transpose!)
    diff_bt = (tail_got - base_got).abs()
    bt_stats = {
        "max_abs": round(float(diff_bt.max()), 5),
        "rel_rms": round(float(torch.linalg.norm(diff_bt) / max(float(torch.linalg.norm(base_got)), 1e-12)), 6),
        "finite": bool(torch.isfinite(tail_got).all()),
    }

    # Warmup fp32_sdpa too
    run_base(fp32_sdpa=True)
    ttnn.synchronize_device(dev)

    # Interleaved timing (ABCA...)
    t_base, t_fp32, t_tail = [], [], []
    c_base, c_fp32, c_tail = [], [], []
    for _ in range(reps):
        tb, cb = _sample_clock(card, lambda: run_base(False), 1)
        tf, cf = _sample_clock(card, lambda: run_base(True), 1)
        tt, ct = _sample_clock(card, run_tail, 1)
        t_base.extend(tb); c_base.extend(cb)
        t_fp32.extend(tf); c_fp32.extend(cf)
        t_tail.extend(tt); c_tail.extend(ct)

    for t in (q_d, k_d, v_d, g_d, b_d, wo_d, z_src, z_work, z_out):
        ttnn.deallocate(t)

    med_b = statistics.median(t_base)
    med_f = statistics.median(t_fp32)
    med_t = statistics.median(t_tail)
    rec = {
        "S": S, "out_t": out_t, "tag": tag or f"auto(r={zt_r},kb={k_buf})", "reps": reps,
        "base_ms": round(med_b, 3), "base_min": round(min(t_base), 3),
        "fp32_ms": round(med_f, 3), "fp32_min": round(min(t_fp32), 3),
        "tail_ms": round(med_t, 3), "tail_min": round(min(t_tail), 3),
        "gain_ms": round(med_b - med_t, 3),
        "gain_pct": round((med_b - med_t) / med_b * 100.0, 2),
        "fold_s_est": round((med_b - med_t) * 0.96, 2),
        "aiclk_base": statistics.median(c_base) if c_base else None,
        "aiclk_tail": statistics.median(c_tail) if c_tail else None,
        "f64_base": m_base,
        "f64_tail": m_tail,
        "tail_vs_base": bt_stats,
    }
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="256,512,1024")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--modes", default="plain,zt")
    ap.add_argument("--out", default="")
    ap.add_argument("--also-1024-r8k2", action="store_true")
    ap.add_argument("--also-bf16-dst", action="store_true")
    ap.add_argument("--also-v6-abl", action="store_true")
    args = ap.parse_args()

    card = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    dev = TT.get_device()
    levers = TT.model_levers(opendde.BH_NORMAL_LEVERS)
    fp32_ckc = (ttnn.MathFidelity.HiFi2, True, True, False)

    rows = []
    with TT.lever_scope(levers):
        for mode in args.modes.split(","):
            out_t = mode.strip() == "zt"
            for s_str in args.sizes.split(","):
                S = int(s_str)
                rec = run_size(S, args.reps, card, out_t, dev, tag="v6_default")
                rows.append(rec)
                print(json.dumps(rec), flush=True)
                if args.out:
                    with open(args.out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                if args.also_v6_abl and out_t and S == 1024:
                    for lbl, kw in [
                        ("v6_math_gate", {"pack_gate": False}),
                        ("v6_fp32_dst", {"ckc_tail_override": fp32_ckc, "pack_gate": False}),
                    ]:
                        rec2 = run_size(S, args.reps, card, True, dev, tag=lbl, **kw)
                        rows.append(rec2)
                        print(json.dumps(rec2), flush=True)
                        if args.out:
                            with open(args.out, "a") as f:
                                f.write(json.dumps(rec2) + "\n")
        ST.ZT_R_OVERRIDE = 0
        ST.K_BUF_OVERRIDE = 0
        ST.ZOUT_READER_OVERRIDE = -1
        ST.GATE_PACK_THREAD_EN = True


if __name__ == "__main__":
    main()
