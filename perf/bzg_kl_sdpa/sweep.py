#!/usr/bin/env python3
"""Per-pipe roofline, stage ablation, and kernel sweep for triatt_sdpa_tail on real in-fold operands (cfcb_512)."""
from __future__ import annotations

import argparse, json, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"

# Configs: name -> dict of triatt_sdpa_tail attributes; "parity": False skips torch.equal check (ablations)
DF_SKIP = 2 | 8 | 64 | 256  # writer skip: AG, z_in/out, final z^T pkts, g read (keeps GATE_EPILOGUE compute ON)

CONFIGS = {
    # --- Bit-exact baseline & config knobs ---
    "default":          ({}, True),
    "dram_in":          ({"_DRAM_IN": True}, True),
    "seed0":            ({"QK_SEED_SRCB": 0}, True),
    "seed1":            ({"QK_SEED_SRCB": 1}, True),
    "seed2":            ({"QK_SEED_SRCB": 2}, True),
    "seed4":            ({"QK_SEED_SRCB": 4}, True),
    "xs1":              ({"SUBEXP_SPLIT": 1}, True),
    "xs2":              ({"SUBEXP_SPLIT": 2}, True),
    "xs3":              ({"SUBEXP_SPLIT": 3}, True),
    "nogatept":         ({"GATE_PACK_THREAD_EN": False}, True),
    "kb1":              ({"K_BUF_OVERRIDE": 1}, True),
    "r2":               ({"ZT_R_OVERRIDE": 2}, True),
    "qc128":            ({"Q_CHUNK_OVERRIDE": 128}, True),
    "qc512":            ({"Q_CHUNK_OVERRIDE": 512}, True),

    # --- Pipe-level ablations (time only) ---
    "abl_all_df":       ({"CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),             # pure compute pipe (SDPA + gate + Wo)
    "abl_all_cmp":      ({"CORE_ABL": 4, "TAIL_ABL": 1}, False),                   # pure dataflow pipe (DRAM + L1 + AG)
    "abl_both":         ({"CORE_ABL": 7, "TAIL_ABL": 1 | DF_SKIP}, False),         # launch + CB handshake floor

    # --- Individual dataflow ablations on real compute ---
    "real_no_kv":       ({"CORE_ABL": 2}, False),
    "real_no_q":        ({"CORE_ABL": 1}, False),
    "real_no_gread":    ({"TAIL_ABL": 256}, False),
    "real_no_z":        ({"TAIL_ABL": 8 | 64}, False),
    "real_no_zt_pkt":   ({"TAIL_ABL": 64}, False),
    "real_no_zt_cpy":   ({"TAIL_ABL": 128}, False),
    "real_no_ag":       ({"TAIL_ABL": 2}, False),
    "real_no_ag_data":  ({"TAIL_ABL": 16}, False),

    # --- Individual dataflow ablations on PURE DATAFLOW (no compute) ---
    "df_no_kv":         ({"CORE_ABL": 4 | 2, "TAIL_ABL": 1}, False),
    "df_no_q":          ({"CORE_ABL": 4 | 1, "TAIL_ABL": 1}, False),
    "df_no_gread":      ({"CORE_ABL": 4, "TAIL_ABL": 1 | 256}, False),
    "df_no_z":          ({"CORE_ABL": 4, "TAIL_ABL": 1 | 8 | 64}, False),
    "df_no_zt_pkt":     ({"CORE_ABL": 4, "TAIL_ABL": 1 | 64}, False),
    "df_no_zt_cpy":     ({"CORE_ABL": 4, "TAIL_ABL": 1 | 128}, False),
    "df_no_ag":         ({"CORE_ABL": 4, "TAIL_ABL": 1 | 2}, False),
    "df_no_ag_data":    ({"CORE_ABL": 4, "TAIL_ABL": 1 | 16}, False),
    "df_r2":            ({"CORE_ABL": 4, "TAIL_ABL": 1, "ZT_R_OVERRIDE": 2}, False),
    "df_r8_kb1":        ({"CORE_ABL": 4, "TAIL_ABL": 1, "ZT_R_OVERRIDE": 8, "K_BUF_OVERRIDE": 1}, False),
    "df_dram_in":       ({"_DRAM_IN": True, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "df_only_reader":   ({"CORE_ABL": 4, "TAIL_ABL": 1 | DF_SKIP}, False),
    "df_only_writer":   ({"CORE_ABL": 4 | 3, "TAIL_ABL": 1}, False),

    # --- Individual compute stage ablations on PURE COMPUTE (no dataflow wait) ---
    "cmp_no_qk":        ({"CORE_ABL": 3 | 8, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_seed":      ({"CORE_ABL": 3 | 2048, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_max":       ({"CORE_ABL": 3 | 16, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_subexp":    ({"CORE_ABL": 3 | 32, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_exp":       ({"CORE_ABL": 3 | 512, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_sumpack":   ({"CORE_ABL": 3 | 1024, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_pv":        ({"CORE_ABL": 3 | 64, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_rsum_rcp":  ({"CORE_ABL": 3 | 128, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_norm_gate": ({"CORE_ABL": 3 | 256, "TAIL_ABL": DF_SKIP}, False),
    "cmp_no_gate_only": ({"CORE_ABL": 3, "TAIL_ABL": 4 | 2 | 8 | 64}, False),
    "cmp_no_wo":        ({"CORE_ABL": 3, "TAIL_ABL": 1 | DF_SKIP}, False),

    # --- Individual compute stage ablations on REAL dataflow (exposed cost) ---
    "real_no_qk":       ({"CORE_ABL": 8}, False),
    "real_no_max":      ({"CORE_ABL": 16}, False),
    "real_no_subexp":   ({"CORE_ABL": 32}, False),
    "real_no_exp":      ({"CORE_ABL": 512}, False),
    "real_no_sumpack":  ({"CORE_ABL": 1024}, False),
    "real_no_pv":       ({"CORE_ABL": 64}, False),
    "real_no_rsum_rcp": ({"CORE_ABL": 128}, False),
    "real_no_normgate": ({"CORE_ABL": 256}, False),
    "real_no_wo":       ({"TAIL_ABL": 1}, False),

    # --- Restructured kernel candidates (bit-exact except fpur which logs max_abs) ---
    "zin_pf":           ({"ZIN_PREFETCH": True}, True),
    "zt_sp4":           ({"ZT_NCRISC_TILES": 4}, True),
    "zt_sp4_zin":       ({"ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),
    "zt_sp5_zin":       ({"ZT_NCRISC_TILES": 5, "ZIN_PREFETCH": True}, True),
    "zt_sp6_zin":       ({"ZT_NCRISC_TILES": 6, "ZIN_PREFETCH": True}, True),
    "zt_sp8_zin":       ({"ZT_NCRISC_TILES": 8, "ZIN_PREFETCH": True}, True),
    "st1":              ({"TAIL_STREAMING": 1}, True),
    "st2":              ({"TAIL_STREAMING": 2}, True),
    "st2_p4":           ({"TAIL_STREAMING": 2, "TAIL_PIPE4": True}, True),
    "st2_s4":           ({"TAIL_STREAMING": 2, "QK_SEED_SRCB": 4}, True),
    "st2_fpur":         ({"TAIL_STREAMING": 2, "TAIL_RSUM_MODE": 1}, True),
    "st2_zt4":          ({"TAIL_STREAMING": 2, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),
    "st2_zt5":          ({"TAIL_STREAMING": 2, "ZT_NCRISC_TILES": 5, "ZIN_PREFETCH": True}, True),
    "st2_zt6":          ({"TAIL_STREAMING": 2, "ZT_NCRISC_TILES": 6, "ZIN_PREFETCH": True}, True),
    "st2_zt4_p4":       ({"TAIL_STREAMING": 2, "TAIL_PIPE4": True, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),
    "st2_zt4_s4":       ({"TAIL_STREAMING": 2, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),
    "st2_zt4_r8kb1":    ({"TAIL_STREAMING": 2, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True, "ZT_R_OVERRIDE": 8, "K_BUF_OVERRIDE": 1}, True),
    "st2_zt4_fpur":     ({"TAIL_STREAMING": 2, "TAIL_RSUM_MODE": 1, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),

    # --- Post-restructure pure-pipe walls ---
    "st2_cmp_wall":     ({"TAIL_STREAMING": 2, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "st2_p4_cmp_wall":  ({"TAIL_STREAMING": 2, "TAIL_PIPE4": True, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "st3":              ({"TAIL_STREAMING": 3}, True),
    "st3_p4":           ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True}, True),
    "st3_s4":           ({"TAIL_STREAMING": 3, "QK_SEED_SRCB": 4}, True),
    "st3_p4_s4":        ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True, "QK_SEED_SRCB": 4}, True),
    "st3_zt4":          ({"TAIL_STREAMING": 3, "ZT_NCRISC_TILES": 4}, True),
    "st3_zt4_zin":      ({"TAIL_STREAMING": 3, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),
    "st3_p4_zt4":       ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True, "ZT_NCRISC_TILES": 4}, True),
    "st3_p4_s4_zt4":    ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),
    "st3_p4_s4_zt3":    ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True}, True),
    "st3_p4_s4_zt5":    ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 5, "ZIN_PREFETCH": True}, True),
    "st3_cmp_wall":     ({"TAIL_STREAMING": 3, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "st3_p4_cmp_wall":  ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "st3_p4_s4_cmp_wall": ({"TAIL_STREAMING": 3, "TAIL_PIPE4": True, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "zt3_df_wall":      ({"ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt4_df_wall":      ({"ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt5_df_wall":      ({"ZT_NCRISC_TILES": 5, "ZIN_PREFETCH": True, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt6_df_wall":      ({"ZT_NCRISC_TILES": 6, "ZIN_PREFETCH": True, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt_sp3":           ({"ZT_NCRISC_TILES": 3}, True),
    "zt_sp3_zin":       ({"ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True}, True),
    "zt_sp2":           ({"ZT_NCRISC_TILES": 2}, True),
    "zt_sp1":           ({"ZT_NCRISC_TILES": 1}, True),
    "zt1_df_wall":      ({"ZT_NCRISC_TILES": 1, "ZIN_PREFETCH": True, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt2_df_wall":      ({"ZT_NCRISC_TILES": 2, "ZIN_PREFETCH": True, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "st3_no_qk":        ({"TAIL_STREAMING": 3, "CORE_ABL": 3 | 8, "TAIL_ABL": DF_SKIP}, False),
    "st3_no_max":       ({"TAIL_STREAMING": 3, "CORE_ABL": 3 | 16, "TAIL_ABL": DF_SKIP}, False),
    "st3_no_subexp":    ({"TAIL_STREAMING": 3, "CORE_ABL": 3 | 32, "TAIL_ABL": DF_SKIP}, False),
    "st3_no_pv":        ({"TAIL_STREAMING": 3, "CORE_ABL": 3 | 64, "TAIL_ABL": DF_SKIP}, False),
    "st3_no_rsum":      ({"TAIL_STREAMING": 3, "CORE_ABL": 3 | 128, "TAIL_ABL": DF_SKIP}, False),
    "st3_no_gate":      ({"TAIL_STREAMING": 3, "CORE_ABL": 3 | 256, "TAIL_ABL": DF_SKIP}, False),
    "st3_no_wo":        ({"TAIL_STREAMING": 3, "CORE_ABL": 3, "TAIL_ABL": 1 | DF_SKIP}, False),

    # --- Stage 5: v4 (MATH/PACK split SUBEXP + MAX||GATE0 + PV||GATE1) + NOC read pacing ---
    "v4_m4":            ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4}, True),
    "v4_m3":            ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 3, "QK_SEED_SRCB": 4}, True),
    "v4_m5":            ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 5, "QK_SEED_SRCB": 4}, True),
    "v4_m4_s3":         ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 3}, True),
    "v4_m4_zt3":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True}, True),
    "v4_m4_zt2":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 2, "ZIN_PREFETCH": True}, True),
    "v4_m4_zt4":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True}, True),
    "v4_m3_zt3":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 3, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True}, True),
    "v4_m5_zt3":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 5, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True}, True),
    "v4_m4_zt3_rp4":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 4}, True),
    "v4_m4_zt3_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m4_zt3_nozin":  ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": False}, True),
    "v4_cmp_m4":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "v4_cmp_m3":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 3, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "v4_cmp_m5":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 5, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "v4_no_qk":         ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3 | 8, "TAIL_ABL": DF_SKIP}, False),
    "v4_no_max":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3 | 16, "TAIL_ABL": DF_SKIP}, False),
    "v4_no_subexp":     ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3 | 32, "TAIL_ABL": DF_SKIP}, False),
    "v4_no_pv":         ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3 | 64, "TAIL_ABL": DF_SKIP}, False),
    "v4_no_rsum":       ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3 | 128, "TAIL_ABL": DF_SKIP}, False),
    "v4_no_gate":       ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3 | 256, "TAIL_ABL": DF_SKIP}, False),
    "v4_no_wo":         ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": 1 | DF_SKIP}, False),
    "zt3_df_rp4":       ({"ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 4, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt3_df_rp8":       ({"ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "df_only_rdr_rp4":  ({"READ_PACE": 4, "CORE_ABL": 4, "TAIL_ABL": 1 | DF_SKIP}, False),
    "df_only_rdr_rp8":  ({"READ_PACE": 8, "CORE_ABL": 4, "TAIL_ABL": 1 | DF_SKIP}, False),
    "df_only_rdr_rp12": ({"READ_PACE": 12, "CORE_ABL": 4, "TAIL_ABL": 1 | DF_SKIP}, False),
    "df_only_rdr_rp16": ({"READ_PACE": 16, "CORE_ABL": 4, "TAIL_ABL": 1 | DF_SKIP}, False),
    "zt3_df_rp12":      ({"ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 12, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt3_df_rp16":      ({"ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 16, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "zt4_df_rp8":       ({"ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True, "READ_PACE": 8, "CORE_ABL": 4, "TAIL_ABL": 1}, False),
    "v4_cmp_m8":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 8, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "v4_cmp_m7":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 7, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "v4_cmp_m6":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "v4_cmp_m2":        ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 2, "QK_SEED_SRCB": 4, "CORE_ABL": 3, "TAIL_ABL": DF_SKIP}, False),
    "v4_m8_zt3_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 8, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m7_zt3_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 7, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m6_zt3_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m5_zt3_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 5, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m2_zt3_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 2, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m3_zt3_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 3, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m4_zt4_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m8_zt4_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 8, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m4_zt3_rp12":   ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 12}, True),
    "v4_m4_zt3_rp16":   ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 4, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 16}, True),
    "v4_m8_zt3_rp16":   ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 8, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 16}, True),
    "v4_m6_zt0_rp0":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 0, "ZIN_PREFETCH": False, "READ_PACE": 0}, True),
    "v4_m6_zt0_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 0, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m6_zt2_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 2, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m6_zt3_rp0":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 0}, True),
    "v4_m6_zt3_rp4":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 4}, True),
    "v4_m6_zt3_rp12":   ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": True, "READ_PACE": 12}, True),
    "v4_m6_zt4_rp0":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True, "READ_PACE": 0}, True),
    "v4_m6_zt4_rp8":    ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 4, "ZIN_PREFETCH": True, "READ_PACE": 8}, True),
    "v4_m6_zt3_nozin":  ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": False, "READ_PACE": 8}, True),
    "v4_m6_zt3_rp0_nz": ({"TAIL_STREAMING": 4, "SUBEXP_MATH_TILES": 6, "QK_SEED_SRCB": 4, "ZT_NCRISC_TILES": 3, "ZIN_PREFETCH": False, "READ_PACE": 0}, True),
}


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--fast-capture", action="store_true",
                    help="Skip cold/warm full folds and stop capture right after call #4.")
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

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-kl-sdpa-"))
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
    state.bind_run("bzg-kl-sdpa", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches)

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
    if not a.fast_capture:
        t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 3)
        t0 = time.perf_counter(); run(); out["warm_s"] = round(time.perf_counter() - t0, 3)
        flush()

    # Capture calls #3 and #4 (one starting, one ending block) on real operands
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
                call=seen[0],
                out_t=bool(out_t),
                rows=rows,
                scale=float(scale),
                ckc=str(ckc),
                lcf_min=min(lcf) if isinstance(lcf, (list, tuple)) else int(lcf),
                tensors={
                    name: dict(shape=list(t.shape), padded=list(t.padded_shape),
                               dtype=str(t.dtype), buf=str(t.memory_config().buffer_type))
                    for name, t in (("q", q), ("k", k), ("v", v), ("mask", mask),
                                    ("g", g), ("wo", wo), ("z_in", z_in), ("z_out", z_out))
                },
            )
            # Save all operands in DRAM so L1 stays clean until replay, then re-place L1 operands right before replay!
            saved = dict(
                meta=meta,
                orig_bufs={n: t.memory_config() for n, t in (("q", q), ("k", k), ("v", v), ("mask", mask), ("g", g))},
                dram_args=(clone_t(q, True), clone_t(k, True), clone_t(v, True), clone_t(mask, True),
                           clone_t(g, True), clone_t(wo, True), clone_t(z_in, True)),
                z_out_shape=list(z_out.shape),
                z_out_dtype=z_out.dtype,
                scale=scale, rows=rows, out_t=out_t, ckc=ckc,
            )
            captured.append(saved)
            if a.fast_capture and seen[0] == 4:
                raise _StopCapture()
        return orig_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=rows, out_t=out_t, ckc=ckc)

    ST.sdpa_tail = hook
    try:
        run()
    except _StopCapture:
        pass
    finally:
        ST.sdpa_tail = orig_sdpa_tail
    import gc; gc.collect()
    sync()
    out["calls_captured"] = [c["meta"] for c in captured]
    flush()

    names = [x.strip() for x in a.configs.split(",") if x.strip()]
    saved_defaults = {
        k: getattr(ST, k)
        for k in ("TAIL_ABL", "CORE_ABL", "ZT_R_OVERRIDE", "K_BUF_OVERRIDE",
                  "Q_CHUNK_OVERRIDE", "GATE_PACK_THREAD_EN", "QK_SEED_SRCB",
                  "SUBEXP_SPLIT", "QK_TILEWISE_MAX", "ALIGN1_PLAIN",
                  "TAIL_STREAMING", "TAIL_PIPE4", "TAIL_RSUM_MODE", "SUBEXP_MATH_TILES",
                  "ZT_NCRISC_TILES", "ZIN_PREFETCH", "READ_PACE")
    }

    def apply_cfg(ov):
        for k, v in saved_defaults.items():
            setattr(ST, k, v)
        for k, v in ov.items():
            if not k.startswith("_"):
                setattr(ST, k, v)

    results = {}
    ref_torch = {}

    def make_operands(c, force_dram=False):
        q_d, k_d, v_d, m_d, g_d, wo_d, zin_d = c["dram_args"]
        if force_dram:
            q, k, v, m, g = q_d, k_d, v_d, m_d, g_d
            owned = []
        else:
            owned = []
            def place(t, name):
                mc = c["orig_bufs"][name]
                if mc.buffer_type == ttnn.BufferType.L1:
                    t2 = ttnn.to_memory_config(t, mc)
                    owned.append(t2)
                    return t2
                return t
            q = place(q_d, "q")
            k = place(k_d, "k")
            v = place(v_d, "v")
            m = place(m_d, "mask")
            g = place(g_d, "g")
        # Poison z_out with NaNs/non-zeros before each compare
        poison = torch.full(c["z_out_shape"], -123.5, dtype=torch.bfloat16)
        z_out = ttnn.from_torch(poison, dtype=c["z_out_dtype"], layout=ttnn.TILE_LAYOUT,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        owned.append(z_out)
        return (q, k, v, m, g, wo_d, zin_d, z_out), owned

    for ci, c in enumerate(captured):
        cname = f"call{c['meta']['call']}"
        results[cname] = {}
        # Run default first to capture reference output
        apply_cfg({})
        args, owned = make_operands(c, force_dram=False)
        res = ST.sdpa_tail(*args, c["scale"], rows=c["rows"], out_t=c["out_t"], ckc=c["ckc"])
        sync()
        assert res is not None, f"default declined on {cname}"
        ref_torch[cname] = ttnn.to_torch(res).clone()
        for t in owned:
            ttnn.deallocate(t)

    for p_idx in range(a.passes):
        for name in names:
            ov, check_parity = CONFIGS[name]
            force_dram = bool(ov.get("_DRAM_IN"))
            apply_cfg(ov)
            for ci, c in enumerate(captured):
                cname = f"call{c['meta']['call']}"
                rec = results[cname].setdefault(name, {"passes": [], "equal": None, "max_abs": None, "declined": False})
                args, owned = make_operands(c, force_dram=force_dram)
                try:
                    # Warmup + parity check
                    r0 = ST.sdpa_tail(*args, c["scale"], rows=c["rows"], out_t=c["out_t"], ckc=c["ckc"])
                    sync()
                    if r0 is None:
                        rec["declined"] = True
                        continue
                    if check_parity and rec["equal"] is None:
                        got = ttnn.to_torch(r0)
                        rec["equal"] = bool(torch.equal(got, ref_torch[cname]))
                        rec["max_abs"] = float((got.float() - ref_torch[cname].float()).abs().max())
                    # Timed blocks with AICLK sampled during
                    ms_blocks = []
                    with during(period=0.05) as clk:
                        for _ in range(a.reps):
                            sync()
                            t0 = time.perf_counter()
                            for _ in range(a.per):
                                ST.sdpa_tail(*args, c["scale"], rows=c["rows"], out_t=c["out_t"], ckc=c["ckc"])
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
            print(f"[p{p_idx}] {name:18s}  start={str(m0):>8s}  end={str(m1):>8s}  eq={c0['equal']}/{c1['equal']}", flush=True)

    apply_cfg({})
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
