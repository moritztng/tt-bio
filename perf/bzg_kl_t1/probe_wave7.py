"""Wave 7 probe: dual-cmd-buf gather (gwr=3 posted, gwr=4 non-posted TRID=1), QORD=4, IL=16 fgd=2, s=0.60 lut2z."""

from __future__ import annotations

import json
import sys
import time

import torch
import ttnn

from tt_bio import trimul_tail
from tt_bio.main import ensure_p300_mesh_descriptor
from tt_bio.ops import _from_torch, _to_torch, _to_torch_fp32
from tt_bio.tenstorrent import _trimul_in_t1_weights, _trimul_pack_weights


def _read_aiclk() -> int:
    try:
        from tt_bio.perf_telemetry import read_aiclk_mhz
        return int(read_aiclk_mhz() or 0)
    except Exception:
        return 0


def _ref_fp64(z_f, g_f, b_f, w_ap, w_ag, w_bp, w_bg, w_g, m_f):
    z = z_f.double()
    mean = z.mean(dim=-1, keepdim=True)
    var = ((z - mean) ** 2).mean(dim=-1, keepdim=True)
    xn = (z - mean) / torch.sqrt(var + 1e-5) * g_f.double() + b_f.double()
    ap = xn @ w_ap.double().T
    ag = xn @ w_ag.double().T
    bp = xn @ w_bp.double().T
    bg = xn @ w_bg.double().T
    a = ap * torch.sigmoid(ag)
    if m_f is not None:
        a = a * m_f.double().unsqueeze(-1)
    b = bp * torch.sigmoid(bg)
    go = xn @ w_g.double().T
    return a.permute(0, 3, 1, 2).contiguous(), b.permute(0, 3, 1, 2).contiguous(), go


def _rel_rms(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = got.double() - ref.double()
    return float(torch.linalg.norm(diff) / (torch.linalg.norm(ref.double()) + 1e-12))


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "a"
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        S, C = 512, 128
        torch.manual_seed(42)
        z_t = torch.randn(1, S, S, C, dtype=torch.bfloat16)
        g_t = torch.ones(C, dtype=torch.bfloat16) + 0.1 * torch.randn(C, dtype=torch.bfloat16)
        b_t = 0.05 * torch.randn(C, dtype=torch.bfloat16)
        w_ap = (torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5))
        w_ag = (torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5))
        w_bp = (torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5))
        w_bg = (torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5))
        w_g = (torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5))

        m512 = torch.ones(1, S, S, dtype=torch.bfloat16)
        m491 = torch.zeros(1, S, S, dtype=torch.bfloat16)
        m491[:, :491, :491] = 1.0

        ref512 = _ref_fp64(z_t, g_t, b_t, w_ap, w_ag, w_bp, w_bg, w_g, m512)
        ref491 = _ref_fp64(z_t, g_t, b_t, w_ap, w_ag, w_bp, w_bg, w_g, m491)

        z_d = _from_torch(z_t, dev, dtype=ttnn.bfloat16)
        m512_d = _from_torch(m512, dev, dtype=ttnn.bfloat16)
        m491_d = _from_torch(m491, dev, dtype=ttnn.bfloat16)

        tw = _trimul_pack_weights(
            {
                "norm_in.weight": g_t,
                "norm_in.bias": b_t,
                "p_in.weight": torch.cat([w_ap, w_bp], dim=0),
                "g_in.weight": torch.cat([w_ag, w_bg], dim=0),
                "g_out.weight": w_g,
                "norm_out.weight": torch.ones(C, dtype=torch.bfloat16),
                "norm_out.bias": torch.zeros(C, dtype=torch.bfloat16),
                "p_out.weight": torch.eye(C, dtype=torch.bfloat16),
            },
            dev,
        )
        t1w = _trimul_in_t1_weights(tw, dev, "in", C, C)

        base_fg = dict(
            T1_IL=8, T1_SPLIT=True, T1_PSIG=True, T1_PSIG_NOSTALL=True, T1_NB=8,
            T1_LN_BATCH=True, T1_LN_FUSED=True, T1_LN_FID="hifi2", T1_H_OUTER=True,
            T1_RR=True, T1_WFL=True, T1_DIRECT_L1_A=False, T1_Q_ORDER=2,
            T1_GATH_WR=4, T1_WR_PACE=False, T1_ABL=0, SIGPOLY_OV=4, T1_FGD=4,
            T1_ZPRE=2, T1_ZIL=False, T1_GRID=None, T1_GO_DEPTH=4,
        )

        if part == "a":
            arms = [
                ("ship_il4_m512", "m512", False, dict(
                    T1_IL=4, T1_SPLIT=True, T1_PSIG=True, T1_PSIG_NOSTALL=False, T1_NB=8,
                    T1_LN_BATCH=False, T1_LN_FUSED=False, T1_LN_FID="hifi4", T1_H_OUTER=False,
                    T1_RR=False, T1_WFL=True, T1_DIRECT_L1_A=False, T1_Q_ORDER=0,
                    T1_GATH_WR=0, T1_WR_PACE=False, T1_ABL=0, SIGPOLY_OV=None, T1_FGD=4,
                    T1_ZPRE=2, T1_ZIL=False, T1_GRID=None, T1_GO_DEPTH=4,
                )),
                ("il8_q2_gwr1_l2z", "m512", True, {**base_fg, "T1_GATH_WR": 1}),
                ("il8_q2_gwr4_l2z", "m512", True, {**base_fg, "T1_GATH_WR": 4}),
                ("il8_q2_gwr3_l2z", "m512", True, {**base_fg, "T1_GATH_WR": 3}),
                ("il8_q2_gwr4_nb4", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_NB": 4}),
                ("il8_q2_gwr4_nb16", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_NB": 16}),
                ("il8_q2_gwr4_zpre1", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_ZPRE": 1, "T1_ZIL": True}),
                ("il8_q2_gwr4_wfl0", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_WFL": False}),
                ("il8_q2_gwr4_p6", "m512", True, {**base_fg, "T1_GATH_WR": 4, "SIGPOLY_OV": 2}),
                ("il8_q1_gwr4_l2z", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_Q_ORDER": 1, "T1_DIRECT_L1_A": True}),
                ("il8_q4_gwr4_l2z", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_Q_ORDER": 4}),
                ("il8_q2_gwr4_m491", "m491", True, {**base_fg, "T1_GATH_WR": 4}),
                ("il8_q2_gwr3_m491", "m491", True, {**base_fg, "T1_GATH_WR": 3}),
                ("dm_q2_gwr1", "m512", True, {**base_fg, "T1_GATH_WR": 1, "T1_ABL": 15 | 512}),
                ("dm_q2_gwr4", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_ABL": 15 | 512}),
                ("dm_q2_gwr3", "m512", True, {**base_fg, "T1_GATH_WR": 3, "T1_ABL": 15 | 512}),
            ]
        else:
            arms = [
                ("ship_il4_m512", "m512", False, dict(
                    T1_IL=4, T1_SPLIT=True, T1_PSIG=True, T1_PSIG_NOSTALL=False, T1_NB=8,
                    T1_LN_BATCH=False, T1_LN_FUSED=False, T1_LN_FID="hifi4", T1_H_OUTER=False,
                    T1_RR=False, T1_WFL=True, T1_DIRECT_L1_A=False, T1_Q_ORDER=0,
                    T1_GATH_WR=0, T1_WR_PACE=False, T1_ABL=0, SIGPOLY_OV=None, T1_FGD=4,
                    T1_ZPRE=2, T1_ZIL=False, T1_GRID=None, T1_GO_DEPTH=4,
                )),
                ("il8_q2_gwr4_l2z55", "m512", True, {**base_fg, "T1_GATH_WR": 4, "SIGPOLY_OV": 4}),
                ("il8_q2_gwr4_l2z60", "m512", True, {**base_fg, "T1_GATH_WR": 4, "SIGPOLY_OV": 5}),
                ("il8_q2_gwr3_l2z60", "m512", True, {**base_fg, "T1_GATH_WR": 3, "SIGPOLY_OV": 5}),
                ("il8_q2_gwr4_l2z60_m491", "m491", True, {**base_fg, "T1_GATH_WR": 4, "SIGPOLY_OV": 5}),
                ("il8_q2_gwr4_nosig", "m512", True, {**base_fg, "T1_GATH_WR": 4, "T1_ABL": 512}),
                ("il8_q2_gwr3_nosig", "m512", True, {**base_fg, "T1_GATH_WR": 3, "T1_ABL": 512}),
                ("cp_il8_l2z60", "m512", True, {**base_fg, "T1_GATH_WR": 4, "SIGPOLY_OV": 5, "T1_ABL": 16 | 32 | 64}),
                ("il16_q2_gwr4_fgd2", "m512", True, {**base_fg, "T1_IL": 16, "T1_FGD": 2, "T1_GATH_WR": 4, "SIGPOLY_OV": 5}),
                ("il16_q2_gwr3_fgd2", "m512", True, {**base_fg, "T1_IL": 16, "T1_FGD": 2, "T1_GATH_WR": 3, "SIGPOLY_OV": 5}),
                ("il16_q2_gwr4_12x9", "m512", True, {**base_fg, "T1_IL": 16, "T1_FGD": 2, "T1_GATH_WR": 4, "SIGPOLY_OV": 5, "T1_GRID": (12, 9)}),
                ("il16_q1_gwr4_fgd2", "m512", True, {**base_fg, "T1_IL": 16, "T1_FGD": 2, "T1_GATH_WR": 4, "SIGPOLY_OV": 5, "T1_Q_ORDER": 1, "T1_DIRECT_L1_A": True}),
            ]

        orig = {k: getattr(trimul_tail, k) for k in base_fg}

        def apply(cfg):
            for k, v in cfg.items():
                setattr(trimul_tail, k, v)

        def call_arm(mkey, fgate):
            md = m512_d if mkey == "m512" else m491_d
            return trimul_tail.trimul_in_t1(
                z_d, t1w, S, mask=md, a_l1=True, mask01=fgate, fgate=fgate,
            )

        def run_one(name, mkey, fgate, cfg, n_reps=40):
            apply(cfg)
            for _ in range(3):
                out = call_arm(mkey, fgate)
                for t in out:
                    t.deallocate(True)
            ttnn.synchronize_device(dev)
            clk0 = _read_aiclk()
            t0 = time.perf_counter()
            outs = []
            for _ in range(n_reps):
                out = call_arm(mkey, fgate)
                outs.append(out)
                if len(outs) > 1:
                    for t in outs.pop(0):
                        t.deallocate(True)
            ttnn.synchronize_device(dev)
            dt = (time.perf_counter() - t0) * 1000.0 / n_reps
            clk1 = _read_aiclk()
            for o in outs:
                for t in o:
                    t.deallocate(True)
            return dt, min(c for c in (clk0, clk1) if c > 0) if (clk0 or clk1) else 0

        checks = {}
        for name, mkey, fgate, cfg in arms:
            apply(cfg)
            out = call_arm(mkey, fgate)
            ttnn.synchronize_device(dev)
            info = {}
            if cfg.get("T1_ABL", 0) == 0:
                ref = ref512 if mkey == "m512" else ref491
                a_h = _to_torch(out[0], (1, C, S, S))
                b_h = _to_torch(out[1], (1, C, S, S))
                g_h = _to_torch(out[2], (1, S, S, C))
                info["rel64"] = [
                    round(_rel_rms(a_h, ref[0]), 6),
                    round(_rel_rms(b_h, ref[1]), 6),
                    round(_rel_rms(g_h, ref[2]), 6),
                ]
                if mkey == "m491":
                    info["m0"] = float(a_h[:, :, 491:, :].abs().max().item())
            for t in out:
                t.deallocate(True)
            checks[name] = info
            print(f"[check] {name:30s} {info}", flush=True)

        base_arm = arms[0]
        results = {}
        for name, mkey, fgate, cfg in arms:
            if name == base_arm[0]:
                t_a1, c1 = run_one(*base_arm)
                t_a2, c2 = run_one(*base_arm)
                results[name] = dict(ms=round((t_a1 + t_a2) / 2, 4), delta=0.0, mhz=c2, min_mhz=min(c1, c2), **checks[name])
                continue
            t_a1, c1 = run_one(*base_arm)
            t_b1, c2 = run_one(name, mkey, fgate, cfg)
            t_b2, c3 = run_one(name, mkey, fgate, cfg)
            t_a2, c4 = run_one(*base_arm)
            a_ms = (t_a1 + t_a2) / 2
            b_ms = (t_b1 + t_b2) / 2
            results[name] = dict(
                ms=round(b_ms, 4), delta=round(b_ms - a_ms, 4),
                mhz=int(round((c2 + c3) / 2)), min_mhz=min(c1, c2, c3, c4),
                **checks[name],
            )

        print(f"\n=== WAVE 7{part.upper()} SUMMARY ===", flush=True)
        for name, r in results.items():
            print(
                f"{name:30s}  ms={r['ms']:7.4f}  d={r['delta']:+7.4f}  "
                f"mhz={r['mhz']:4d} (min {r['min_mhz']:4d})  "
                f"rel64={r.get('rel64')}  m0={r.get('m0')}",
                flush=True,
            )
        with open(f"/tmp/bzg_kl_t1_wave7{part}.json", "w") as f:
            json.dump(results, f, indent=2)
        apply(orig)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
