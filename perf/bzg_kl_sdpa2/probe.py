#!/usr/bin/env python3
"""Per-pipe roofline, precision screen (float64 ref), and kernel sweep for triatt_sdpa_tail on cfcb_512."""
from __future__ import annotations

import argparse, json, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"

DF_SKIP = 2 | 8 | 64 | 256  # skip AG, z_in/out, z^T pkts, g read (keeps compute + GATE ON)


def _configs():
    import ttnn
    CKC_LOFI = (ttnn.MathFidelity.LoFi, True, False, False)
    CKC_HIFI2 = (ttnn.MathFidelity.HiFi2, True, False, False)
    return {
        # Baseline & precision screens
        "default":          ({}, True),
        "lofi":             ({"_CKC": CKC_LOFI}, True),
        "hifi2_ref":        ({"_CKC": CKC_HIFI2}, True),

        # Pure pipe walls on v4
        "v4_no_z":          ({"TAIL_ABL": 8 | 64}, False),
        "v4_no_zt_cpy":     ({"TAIL_ABL": 128}, False),
        "v4_no_zt_pkt":     ({"TAIL_ABL": 64}, False),
        "v4_no_df":         ({"TAIL_ABL": DF_SKIP}, False),
        "v4_no_wo":         ({"TAIL_ABL": 1}, False),
        "v4_no_gate":       ({"TAIL_ABL": 4}, False),
        "lofi_no_df":       ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP}, False),
        "lofi_no_zt_cpy":   ({"_CKC": CKC_LOFI, "TAIL_ABL": 128}, False),
        "lofi_no_z":        ({"_CKC": CKC_LOFI, "TAIL_ABL": 8 | 64}, False),

        # Surgical compute stage ablations (on LoFi + zero-dataflow: DF_SKIP + CORE_ABL=3)
        "lofi_pure":        ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3}, False),
        "lofi_no_seed":     ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 1}, False),
        "lofi_no_qk":       ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 2}, False),
        "lofi_no_max":      ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 4}, False),
        "lofi_no_exp":      ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 8}, False),
        "lofi_no_sumpack":  ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 16}, False),
        "lofi_no_pv":       ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 32}, False),
        "lofi_no_rsum":     ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 64}, False),
        "lofi_no_sub":      ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 128}, False),
        "lofi_no_wo":       ({"_CKC": CKC_LOFI, "TAIL_ABL": DF_SKIP | 1, "CORE_ABL": 3}, False),
        "hifi2_pure":       ({"TAIL_ABL": DF_SKIP, "CORE_ABL": 3}, False),
        "hifi2_no_exp":     ({"TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 8}, False),
        "hifi2_no_sumpack": ({"TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 16}, False),
        "hifi2_no_seed":    ({"TAIL_ABL": DF_SKIP, "CORE_ABL": 3, "COMP_ABL": 1}, False),

        # Surgical dataflow ablations + ZT_NCRISC_TILES + SUBEXP_MATH_TILES + IM_BFP8
        "lofi_no_qkv":      ({"_CKC": CKC_LOFI, "CORE_ABL": 3}, False),
        "lofi_no_ag":       ({"_CKC": CKC_LOFI, "TAIL_ABL": 2 | 16}, False),
        "lofi_no_zin":      ({"_CKC": CKC_LOFI, "TAIL_ABL": 512}, False),
        "lofi_no_g":        ({"_CKC": CKC_LOFI, "TAIL_ABL": 256}, False),
        "lofi_no_zt_pkt":   ({"_CKC": CKC_LOFI, "TAIL_ABL": 64}, False),
        "lofi_sp2":         ({"_CKC": CKC_LOFI, "ZT_NCRISC_TILES": 2}, True),
        "lofi_sp1":         ({"_CKC": CKC_LOFI, "ZT_NCRISC_TILES": 1}, True),
        "lofi_sp0":         ({"_CKC": CKC_LOFI, "ZT_NCRISC_TILES": 0}, True),
        "lofi_m5":          ({"_CKC": CKC_LOFI, "SUBEXP_MATH_TILES": 5}, True),
        "lofi_m7":          ({"_CKC": CKC_LOFI, "SUBEXP_MATH_TILES": 7}, True),
        "lofi_m8":          ({"_CKC": CKC_LOFI, "SUBEXP_MATH_TILES": 8}, True),
        "hifi2_m5":         ({"SUBEXP_MATH_TILES": 5}, True),
        "hifi2_m7":         ({"SUBEXP_MATH_TILES": 7}, True),
        "hifi2_sp2":        ({"ZT_NCRISC_TILES": 2}, True),
        "im_bfp8":          ({"IM_BFP8": True}, True),
        "im_bfp8_lofi":     ({"IM_BFP8": True, "_CKC": CKC_LOFI}, True),
        "im_bfp8_r8_lofi":  ({"IM_BFP8": True, "ZT_R_OVERRIDE": 8, "_CKC": CKC_LOFI}, True),

        # Pass 2 dual-pipe levers (individual + stacked, HiFi2 bit-exact + LoFi graded)
        "zt_var":           ({"ZT_VAR_BLK": 1}, True),
        "zt_var_sp4":       ({"ZT_VAR_BLK": 1, "ZT_NCRISC_TILES": 4}, True),
        "exp_cont":         ({"EXP_CONT": True}, True),
        "frecip1":          ({"FAST_RECIP": 1}, True),
        "frecip2":          ({"FAST_RECIP": 2}, True),
        "lut2":             ({"GATE_POLY_MODE": 3}, True),
        "h2_exact":         ({"ZT_VAR_BLK": 1, "EXP_CONT": True}, True),
        "h2_frecip1":       ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1}, True),
        "h2_full":          ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3}, True),
        "lofi_zt":          ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1}, True),
        "lofi_zt_exp":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True}, True),
        "lofi_zt_exp_r1":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1}, True),
        "lofi_full":        ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3}, True),
        "lofi_full_sp4":    ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3, "ZT_NCRISC_TILES": 4}, True),
        "lofi_full_m5":     ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3, "SUBEXP_MATH_TILES": 5}, True),
        "lofi_full_m7":     ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3, "SUBEXP_MATH_TILES": 7}, True),
        "lofi_full_nodf":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3}, False),
        "lofi_full_nopkt":  ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3, "TAIL_ABL": 64}, False),
        "lofi_full_nocpy":  ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "GATE_POLY_MODE": 3, "TAIL_ABL": 128}, False),

        # Pass 2 dataflow wall attack (KV_TRID, ZIN_EARLY, ZT_VAR_BLK=2 paced 2-buf R=4, ZT_NCRISC_TILES=0..3)
        "h2_v1_kv":         ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True}, True),
        "h2_v1_ze":         ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True}, True),
        "h2_v1_fix":        ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True}, True),
        "h2_v2_fix":        ({"ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True}, True),
        "h2_v1_exact_fix":  ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "KV_TRID": True, "ZIN_EARLY": True}, True),
        "h2_v2_exact_fix":  ({"ZT_VAR_BLK": 2, "EXP_CONT": True, "KV_TRID": True, "ZIN_EARLY": True}, True),
        "h2_v1_sp2":        ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2}, True),
        "h2_v2_sp2":        ({"ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2}, True),
        "h2_v1_sp0":        ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 0}, True),
        "lofi_v1_kv":       ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True}, True),
        "lofi_v1_ze":       ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True}, True),
        "lofi_v1_fix":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True}, True),
        "lofi_v2_fix":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True}, True),
        "lofi_v1_sp2":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2}, True),
        "lofi_v1_sp1":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 1}, True),
        "lofi_v1_sp0":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 0}, True),
        "lofi_v2_sp2":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2}, True),
        "lofi_v1_rp0":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "READ_PACE": 0}, True),
        "lofi_v1_rp16":     ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "READ_PACE": 16}, True),
        "lofi_v1_no_zin":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "TAIL_ABL": 512}, False),
        "lofi_v1_no_ag":    ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "TAIL_ABL": 2 | 16}, False),
        "lofi_v1_no_kv":    ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "CORE_ABL": 2}, False),
        "lofi_v1_nodf":     ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "TAIL_ABL": DF_SKIP, "CORE_ABL": 3}, False),

        # Pass 3: KV_CHAIN_EN=False + SUBEXP_MATH_TILES + ZT_VAR_BLK=2 tuning
        "h2_v1_sp2_nk":     ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2, "KV_CHAIN_EN": False}, True),
        "h2_v2_sp3_nk":     ({"ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 3, "KV_CHAIN_EN": False}, True),
        "h2_v2_sp2_nk":     ({"ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2, "KV_CHAIN_EN": False}, True),
        "h2_v1_sp2_m5":     ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2, "SUBEXP_MATH_TILES": 5}, True),
        "h2_v1_sp2_m7":     ({"ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2, "SUBEXP_MATH_TILES": 7}, True),
        "lofi_v2_nk_sp3":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 3, "KV_CHAIN_EN": False}, True),
        "lofi_v2_nk_sp4":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 4, "KV_CHAIN_EN": False}, True),
        "lofi_v2_nk_sp2":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 2, "KV_CHAIN_EN": False}, True),
        "lofi_v1_nk_sp3":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 3, "KV_CHAIN_EN": False}, True),
        "lofi_v1_nk_sp4":   ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 1, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 4, "KV_CHAIN_EN": False}, True),
        "lofi_v2_m5":       ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "SUBEXP_MATH_TILES": 5}, True),
        "lofi_v2_m7":       ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "SUBEXP_MATH_TILES": 7}, True),
        "lofi_v2_sp4":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 4}, True),
        "lofi_v2_rp4":      ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "READ_PACE": 4}, True),
        "lofi_v2_rp16":     ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "KV_TRID": True, "ZIN_EARLY": True, "READ_PACE": 16}, True),
        "lofi_v2_nk_m5":    ({"_CKC": CKC_LOFI, "ZT_VAR_BLK": 2, "EXP_CONT": True, "FAST_RECIP": 1, "ZIN_EARLY": True, "ZT_NCRISC_TILES": 3, "KV_CHAIN_EN": False, "SUBEXP_MATH_TILES": 5}, True),
    }


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def _f64_ref(q_t, k_t, v_t, m_t, g_t, wo_t, zin_t, scale: float, rows: int | None, out_t: bool, step: int = 16):
    import torch
    S = int(rows) if rows is not None else int(q_t.shape[2])
    B_full = int(q_t.shape[0])
    idx = slice(0, B_full, step)
    q = q_t[idx, :, :S, :].double()
    k = k_t[idx, :, :S, :].double()
    v = v_t[idx, :, :S, :].double()
    m = m_t[:, :, :S, :S].double()
    g = g_t[idx, :, :S, :].double()
    wo = wo_t.double().reshape(wo_t.shape[-2], wo_t.shape[-1])
    zin = zin_t.reshape(B_full, S, -1)[idx].double()
    logits = (torch.matmul(q, k.transpose(-2, -1)) + m) * float(scale)
    p = torch.softmax(logits, dim=-1)
    o = torch.matmul(p, v) * torch.sigmoid(g)
    B, H, _, DH = o.shape
    y = o.permute(0, 2, 1, 3).reshape(B, S, H * DH)
    z = zin + torch.matmul(y, wo)
    if out_t:
        z = z.transpose(0, 1).contiguous()
    return z, idx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--configs", default="default,lofi,v4_no_zt_cpy,v4_no_z,v4_no_df,lofi_no_df")
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_sdpa_tail as ST
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    CONFIGS = _configs()

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-kl-sdpa2-"))
    p = work / "v0.yaml"
    p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                 f"      sequence: {_sequence(FIXTURE)[:a.tokens or None]}\n      msa: empty\n")
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-kl-sdpa2", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)]

    dev = T.get_device()
    sync = lambda: ttnn.synchronize_device(dev)  # noqa: E731
    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        grid=list(T.COMPUTE_GRID_MAIN),
        tokens=a.tokens or 512,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    captured = []
    orig_sdpa_tail = ST.sdpa_tail
    seen = [0]

    class _StopCapture(Exception):
        pass

    def clone_t(t, to_dram=False):
        mc = ttnn.DRAM_MEMORY_CONFIG if to_dram else t.memory_config()
        return ttnn.clone(t, memory_config=mc, dtype=t.dtype)

    def hook(q, k, v, mask, g, wo, z_in, z_out, scale, rows=None, out_t=False, ckc=None):
        seen[0] += 1
        if seen[0] in (3, 4):
            lcf = ttnn.get_memory_view(dev, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
            meta = dict(
                call=seen[0], out_t=bool(out_t), rows=rows, scale=float(scale), ckc=str(ckc),
                lcf_min=min(lcf) if isinstance(lcf, (list, tuple)) else int(lcf),
                tensors={
                    name: dict(shape=list(t.shape), padded=list(t.padded_shape),
                               dtype=str(t.dtype), buf=str(t.memory_config().buffer_type))
                    for name, t in (("q", q), ("k", k), ("v", v), ("mask", mask),
                                    ("g", g), ("wo", wo), ("z_in", z_in), ("z_out", z_out))
                },
            )
            saved = dict(
                meta=meta,
                orig_bufs={n: t.memory_config() for n, t in (("q", q), ("k", k), ("v", v), ("mask", mask), ("g", g))},
                dram_args=(clone_t(q, True), clone_t(k, True), clone_t(v, True), clone_t(mask, True),
                           clone_t(g, True), clone_t(wo, True), clone_t(z_in, True)),
                z_out_shape=list(z_out.shape), z_out_dtype=z_out.dtype,
                scale=scale, rows=rows, out_t=out_t, ckc=ckc,
            )
            captured.append(saved)
            if seen[0] == 4:
                raise _StopCapture()
        return orig_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=rows, out_t=out_t, ckc=ckc)

    ST.sdpa_tail = hook
    try:
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            model.predict_many(batches)
    except _StopCapture:
        pass
    finally:
        ST.sdpa_tail = orig_sdpa_tail
    import gc; gc.collect()
    sync()
    out["calls_captured"] = [c["meta"] for c in captured]
    flush()

    knob_names = [
        "TAIL_ABL", "ZT_R_OVERRIDE", "K_BUF_OVERRIDE", "Q_CHUNK_OVERRIDE",
        "GATE_PACK_THREAD_EN", "QK_SEED_SRCB", "SUBEXP_SPLIT", "QK_TILEWISE_MAX",
        "ALIGN1_PLAIN", "TAIL_STREAMING", "SUBEXP_MATH_TILES",
        "ZT_NCRISC_TILES", "ZIN_PREFETCH", "READ_PACE",
        "ZT_VAR_BLK", "ZIN_EARLY", "KV_TRID", "KV_CHAIN_EN", "EXP_CONT", "FAST_RECIP", "GATE_POLY_MODE",
        "COMP_ABL", "CORE_ABL", "IM_BFP8",
    ]
    saved_defaults = {k: getattr(ST, k) for k in knob_names if hasattr(ST, k)}

    def apply_cfg(ov):
        for k, v in saved_defaults.items():
            setattr(ST, k, v)
        for k, v in ov.items():
            if not k.startswith("_") and hasattr(ST, k):
                setattr(ST, k, v)

    def make_operands(c):
        q_d, k_d, v_d, m_d, g_d, wo_d, zin_d = c["dram_args"]
        owned = []
        def place(t, name):
            mc = c["orig_bufs"][name]
            if mc.buffer_type == ttnn.BufferType.L1:
                t2 = ttnn.to_memory_config(t, mc)
                owned.append(t2)
                return t2
            return t
        q, k, v, m, g = place(q_d, "q"), place(k_d, "k"), place(v_d, "v"), place(m_d, "mask"), place(g_d, "g")
        poison = torch.full(c["z_out_shape"], -123.5, dtype=torch.bfloat16)
        z_out = ttnn.from_torch(poison, dtype=c["z_out_dtype"], layout=ttnn.TILE_LAYOUT,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        owned.append(z_out)
        return (q, k, v, m, g, wo_d, zin_d, z_out), owned

    results = {}
    ref_torch = {}
    ref_f64 = {}
    for c in captured:
        cname = f"call{c['meta']['call']}"
        results[cname] = {}
        apply_cfg({})
        args, owned = make_operands(c)
        res = ST.sdpa_tail(*args, c["scale"], rows=c["rows"], out_t=c["out_t"], ckc=c["ckc"])
        sync()
        assert res is not None, f"default declined on {cname}"
        ref_torch[cname] = ttnn.to_torch(res).clone()
        for t in owned:
            ttnn.deallocate(t)
        q_d, k_d, v_d, m_d, g_d, wo_d, zin_d = c["dram_args"]
        ref_f64[cname] = _f64_ref(
            ttnn.to_torch(q_d), ttnn.to_torch(k_d), ttnn.to_torch(v_d),
            ttnn.to_torch(m_d), ttnn.to_torch(g_d), ttnn.to_torch(wo_d), ttnn.to_torch(zin_d),
            c["scale"], c["rows"], c["out_t"],
        )

    names = [x.strip() for x in a.configs.split(",") if x.strip()]
    for p_idx in range(a.passes):
        for name in names:
            ov, check_parity = CONFIGS[name]
            ckc_ov = ov.get("_CKC")
            apply_cfg(ov)
            for c in captured:
                cname = f"call{c['meta']['call']}"
                rec = results[cname].setdefault(
                    name, {"passes": [], "equal": None, "max_abs": None, "rel_f64": None, "declined": False}
                )
                args, owned = make_operands(c)
                use_ckc = ckc_ov if ckc_ov is not None else c["ckc"]
                try:
                    r0 = ST.sdpa_tail(*args, c["scale"], rows=c["rows"], out_t=c["out_t"], ckc=use_ckc)
                    sync()
                    if r0 is None:
                        rec["declined"] = True
                        continue
                    if check_parity and rec["equal"] is None:
                        got = ttnn.to_torch(r0)
                        rec["equal"] = bool(torch.equal(got, ref_torch[cname]))
                        rec["max_abs"] = round(float((got.float() - ref_torch[cname].float()).abs().max()), 6)
                        f64, b_idx = ref_f64[cname]
                        g3 = got.reshape(got.shape[-3], got.shape[-2], got.shape[-1])
                        g_sl = (g3[:, b_idx, :] if c["out_t"] else g3[b_idx, :, :]).double()
                        rec["rel_f64"] = round(float((g_sl - f64).norm() / f64.norm()), 6)
                    ms_blocks = []
                    with during(period=0.05) as clk:
                        for _ in range(a.reps):
                            sync()
                            t0 = time.perf_counter()
                            for _ in range(a.per):
                                ST.sdpa_tail(*args, c["scale"], rows=c["rows"], out_t=c["out_t"], ckc=use_ckc)
                            sync()
                            ms_blocks.append((time.perf_counter() - t0) * 1000.0 / a.per)
                    med = round(statistics.median(ms_blocks), 4)
                    rec["passes"].append(dict(median_ms=med, min_ms=round(min(ms_blocks), 4),
                                              clock=clk.line(), load=round(os.getloadavg()[0], 2)))
                except Exception as exc:
                    rec["error"] = str(exc)[:300]
                finally:
                    for t in owned:
                        ttnn.deallocate(t)
                    ST._CACHE.clear()
            out["results"] = results
            flush()
            c0 = results[f"call{captured[0]['meta']['call']}"][name]
            c1 = results[f"call{captured[1]['meta']['call']}"][name] if len(captured) > 1 else c0
            m0 = c0["passes"][-1]["median_ms"] if c0["passes"] else ("DECL" if c0["declined"] else c0.get("error", "ERR"))
            m1 = c1["passes"][-1]["median_ms"] if c1["passes"] else ("DECL" if c1["declined"] else c1.get("error", "ERR"))
            clk0 = c0["passes"][-1]["clock"] if c0["passes"] else "-"
            print(f"[p{p_idx}] {name:18s}  start={str(m0):>8s}  end={str(m1):>8s}  eq={c0['equal']}/{c1['equal']}  rel64={c0['rel_f64']}/{c1['rel_f64']}  {clk0}", flush=True)

    apply_cfg({})
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
