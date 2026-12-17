#!/usr/bin/env python3
"""Stage-1 ablation, NOC pacing, TR, and pilot-split replay sweep for triatt_ln on real cfcb_512 operands.

Captures real in-fold triatt_ln.ln_qkvgb_heads calls (3rd and 4th calls = start + end of layer 1), logs exact call
counts by (transposed, l1_outs, shape, ckc) across the fold, poisons outputs before every compared call so unwritten
rows cannot falsely pass torch.equal, samples AICLK during every timed block, and compares bit-exact against reference.

    TT_VISIBLE_DEVICES=4 python3 perf/bzg_kl_triattln/sweep.py --suite ablation --out out/abl_c4.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"

SUITES = {
    "ablation": {
        "default": {},
        "dram_outs": {"L1_OUTS": ""},
        "l1_hp": {"L1_NO_HP": False},
        "opt_cmp": {"OPT_CMP": 1},
        "bg_cpu": {"BG_CPU": 1},
        "lnblk4": {"LN_BLK": 4},
        "abl1_noln": {"ABL": 1},
        "abl2_noproj": {"ABL": 2},
        "abl3_df": {"ABL": 3},
        "abl4_nowr": {"ABL": 4},
        "abl8_nox": {"ABL": 8},
        "abl12_cmpw": {"ABL": 12},
        "abl16_now": {"ABL": 16},
        "abl19_df_now": {"ABL": 19},
        "abl28_cmp": {"ABL": 28},
        "abl31_floor": {"ABL": 31},
        "opt_cmp_abl28": {"ABL": 28, "OPT_CMP": 1},
        "lnblk4_abl28": {"ABL": 28, "LN_BLK": 4},
        "bg_cpu_abl3": {"ABL": 3, "BG_CPU": 1},
        "l1_hp_abl3": {"ABL": 3, "L1_NO_HP": False},
        "dram_abl3": {"ABL": 3, "L1_OUTS": ""},
    },
    "pacing": {
        "default": {},
        "rp2": {"R_PACE": 2},
        "rp4": {"R_PACE": 4},
        "rp8": {"R_PACE": 8},
        "wp4": {"W_PACE": 4},
        "wp8": {"W_PACE": 8},
        "wp16": {"W_PACE": 16},
        "rrot": {"R_ROT": 1},
        "rp4_wp8_rrot": {"R_PACE": 4, "W_PACE": 8, "R_ROT": 1},
        "wrp4": {"WR_PACE": 4},
        "wrp8": {"WR_PACE": 8},
        "l1_hp": {"L1_NO_HP": False},
        "l1_hp_rp4": {"L1_NO_HP": False, "R_PACE": 4},
        "rb2_rp2": {"RB": 2, "R_PACE": 2},
        "rb2_rp4": {"RB": 2, "R_PACE": 4},
        "rb8_rp4": {"RB": 8, "R_PACE": 4},
        "bg_cpu_opt": {"BG_CPU": 1, "OPT_CMP": 1, "R_PACE": 4, "W_PACE": 8, "R_ROT": 1, "L1_NO_HP": False},
        "abl3_base": {"ABL": 3},
        "rp2_abl3": {"ABL": 3, "R_PACE": 2},
        "rp4_abl3": {"ABL": 3, "R_PACE": 4},
        "rp8_abl3": {"ABL": 3, "R_PACE": 8},
        "wp8_abl3": {"ABL": 3, "W_PACE": 8},
        "rrot_abl3": {"ABL": 3, "R_ROT": 1},
        "wrp4_abl3": {"ABL": 3, "WR_PACE": 4},
        "l1_hp_abl3": {"ABL": 3, "L1_NO_HP": False},
        "all_df_abl3": {"ABL": 3, "R_PACE": 4, "W_PACE": 8, "R_ROT": 1, "L1_NO_HP": False, "BG_CPU": 1},
    },
    "tr": {
        "default": {},
        "rp2": {"R_PACE": 2},
        "rp4": {"R_PACE": 4},
        "rp8": {"R_PACE": 8},
        "shuf16": {"TR_SHUF_PACE": 16},
        "shuf32": {"TR_SHUF_PACE": 32},
        "shuf64": {"TR_SHUF_PACE": 64},
        "rrot": {"R_ROT": 1},
        "wp8": {"W_PACE": 8},
        "rp4_rrot_shuf32": {"R_PACE": 4, "R_ROT": 1, "TR_SHUF_PACE": 32, "W_PACE": 8},
        "rp8_rrot_shuf64": {"R_PACE": 8, "R_ROT": 1, "TR_SHUF_PACE": 64, "W_PACE": 8},
        "abl3_df": {"ABL": 3},
        "abl3_rp4_rrot_shuf32": {"ABL": 3, "R_PACE": 4, "R_ROT": 1, "TR_SHUF_PACE": 32, "W_PACE": 8},
        "abl12_cmpw": {"ABL": 12},
        "abl28_cmp": {"ABL": 28},
    },
    "pilot": {
        "whole": {"SPLIT": 16},
        "default": {"SPLIT": 0},
        "split2": {"SPLIT": 2},
    },
    "s2_cmp": {
        "default": {},
        "w_mcast": {"W_MCAST": 1},
        "l1_hp": {"L1_NO_HP": False},
        "l1_hp_mcast": {"L1_NO_HP": False, "W_MCAST": 1},
        "cb4_b4": {"CMP_BATCH": 4, "BBLK": 4},
        "cb4_b2": {"CMP_BATCH": 4, "BBLK": 2},
        "cb4_mm2": {"CMP_BATCH": 4, "BBLK": 4, "MM2X2": 1},
        "cb4_mm2_or4": {"CMP_BATCH": 4, "BBLK": 4, "MM2X2": 1, "OUT_ROWS": 4},
        "cb2_b4": {"CMP_BATCH": 2, "BBLK": 4},
        "stack_b4": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1},
        "stack_b4_rp2": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2},
        "stack_b2_rp2": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 2},
        "stack_mm2_rp2": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "MM2X2": 1, "OUT_ROWS": 4, "BG_CPU": 1, "R_PACE": 2},
        "abl28_base": {"ABL": 28},
        "abl28_cb4_b4": {"ABL": 28, "CMP_BATCH": 4, "BBLK": 4},
        "abl28_cb4_b2": {"ABL": 28, "CMP_BATCH": 4, "BBLK": 2},
        "abl28_cb4_mm2": {"ABL": 28, "CMP_BATCH": 4, "BBLK": 4, "MM2X2": 1, "OUT_ROWS": 4},
        "abl12_mcast": {"ABL": 12, "W_MCAST": 1},
        "abl12_cb4_mcast": {"ABL": 12, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4},
        "abl3_l1_hp_mcast": {"ABL": 3, "L1_NO_HP": False, "W_MCAST": 1},
    },
    "s2_combo": {
        "default": {},
        "l1_hp_rp2": {"L1_NO_HP": False, "R_PACE": 2},
        "l1_hp_rp2_bg": {"L1_NO_HP": False, "R_PACE": 2, "BG_CPU": 1, "OPT_CMP": 1},
        "mcast_hp_rp0": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1},
        "mcast_hp_rp1": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 1},
        "mcast_hp_rp2": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2},
        "mcast_hp_rp3": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 3},
        "mcast_hp_rp4": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 4},
        "mcast_hp_rp2_or4": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2, "OUT_ROWS": 4},
        "mcast_hp_rp2_wr4": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2, "WR_PACE": 4},
        "mcast_hp_rp2_rrot": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2, "R_ROT": 1},
        "mcast_hp_rp2_mm2": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "MM2X2": 1, "OUT_ROWS": 4, "BG_CPU": 1, "R_PACE": 2},
        "mcast_hp_rp0_mm2": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "MM2X2": 1, "OUT_ROWS": 4, "BG_CPU": 1},
        "mcast_hp_rp2_rb2": {"L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2, "RB": 2},
        "nomcast_cb4_hp_rp2": {"L1_NO_HP": False, "W_MCAST": 0, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2},
        "dram_cb4_mcast_rp2": {"L1_OUTS": "", "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2},
    },
    "s3_split": {
        "default": {},
        "sp2_only": {"SPLIT": 2},
        "sp2_nohp_rp1": {"SPLIT": 2, "L1_NO_HP": True, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "sp2_hp_rp1": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "sp2_hp_rp1_b4": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 1},
        "sp2_hp_rp0": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 0},
        "sp2_hp_rp2": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 2},
        "sp2_nohp_rp0": {"SPLIT": 2, "L1_NO_HP": True, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 0},
        "sp2_nohp_rp2": {"SPLIT": 2, "L1_NO_HP": True, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 2},
        "sp2_hp_rp1_rb2": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1, "RB": 2},
        "sp2_hp_rp1_rb1": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1, "RB": 1},
        "sp4_hp_rp1": {"SPLIT": 4, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "sp8_hp_rp1": {"SPLIT": 8, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "sp16_hp_rp1": {"SPLIT": 16, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "sp2_dram_base": {"L1_OUTS": "", "SPLIT": 2},
        "sp16_dram_base": {"L1_OUTS": "", "SPLIT": 16},
        "sp2_dram_stack": {"L1_OUTS": "", "SPLIT": 2, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "sp16_dram_stack": {"L1_OUTS": "", "SPLIT": 16, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "abl28_sp2_cb4_b2": {"ABL": 28, "SPLIT": 2, "CMP_BATCH": 4, "BBLK": 2},
        "abl3_sp2_hp_rp1": {"ABL": 3, "SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "abl3_sp2_nohp_rp1": {"ABL": 3, "SPLIT": 2, "L1_NO_HP": True, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
    },
    "s4_lnfuse": {
        "default": {},
        "sp2_nohp_rp1": {"SPLIT": 2, "L1_NO_HP": True, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1},
        "sp2_nohp_fuse_b4": {"SPLIT": 2, "L1_NO_HP": True, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 1, "LN_FUSE": 1},
        "sp2_nohp_fuse_b2": {"SPLIT": 2, "L1_NO_HP": True, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1, "LN_FUSE": 1},
        "sp2_hp_fuse_b4": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 1, "LN_FUSE": 1},
        "sp2_hp_fuse_b2": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 2, "BG_CPU": 1, "R_PACE": 1, "LN_FUSE": 1},
        "sp2_hp_fuse_rp2": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 2, "LN_FUSE": 1},
        "sp2_hp_fuse_rp0": {"SPLIT": 2, "L1_NO_HP": False, "W_MCAST": 1, "CMP_BATCH": 4, "BBLK": 4, "BG_CPU": 1, "R_PACE": 0, "LN_FUSE": 1},
        "abl28_sp2_fuse_b4": {"ABL": 28, "SPLIT": 2, "CMP_BATCH": 4, "BBLK": 4, "LN_FUSE": 1},
        "abl28_sp2_fuse_b2": {"ABL": 28, "SPLIT": 2, "CMP_BATCH": 4, "BBLK": 2, "LN_FUSE": 1},
    },
}


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), default="ablation")
    ap.add_argument("--configs", default="", help="comma subset of suite configs")
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--force-tr", action="store_true", help="replay captured calls with transposed=True, l1_outs=''")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_ln as TL
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-kl-triattln-"))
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
    state.bind_run("bzg-kl-triattln", cfg)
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
        suite=a.suite,
        force_tr=a.force_tr,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter(); run(); out["warm_s"] = round(time.perf_counter() - t0, 3)
    flush()

    def clone(v):
        if isinstance(v, ttnn.Tensor):
            return ttnn.clone(v, memory_config=v.memory_config(), dtype=v.dtype)
        if isinstance(v, (tuple, list)):
            return type(v)(clone(x) for x in v)
        return v

    def free(v):
        if isinstance(v, ttnn.Tensor):
            ttnn.deallocate(v)
        elif isinstance(v, (tuple, list)):
            for x in v:
                free(x)

    caps = []
    sigs: dict[str, int] = {}
    cnt = [0]
    lev = [None]
    orig_fn = TL.ln_qkvgb_heads

    def wrap(*args, **kw):
        cnt[0] += 1
        x = args[0]
        ckc = args[4]
        sig = f"shp={list(x.shape)} xbuf={x.memory_config().buffer_type} ckc={tuple(str(z) for z in ckc)} tr={kw.get('transposed', False)} pitch={kw.get('pitch', False)} bh={kw.get('bias_heads', False)} l1={kw.get('l1_outs', '')}"
        sigs[sig] = sigs.get(sig, 0) + 1
        if cnt[0] in (3, 4):
            caps.append((clone(args), {k: clone(v) for k, v in kw.items()}))
            lev[0] = (T._LEVERS, T._ALSO)
        return orig_fn(*args, **kw)

    TL.ln_qkvgb_heads = wrap
    run()
    TL.ln_qkvgb_heads = orig_fn
    out["total_calls"] = cnt[0]
    out["signatures"] = sigs
    out["captured"] = len(caps)
    if a.force_tr:
        caps = [(ar, {**kw, "transposed": True, "l1_outs": ""}) for ar, kw in caps[:1]]
    flush()

    _orig_build = TL._build
    poison_next = [False]

    def poisoned_build(x, w, ln_w, ln_b, outs, *ba, **bk):
        if poison_next[0]:
            for o in outs:
                f = ttnn.full(o.shape, 1e4, dtype=o.dtype, layout=ttnn.TILE_LAYOUT,
                              device=o.device(), memory_config=o.memory_config())
                ttnn.copy(f, o)
                ttnn.deallocate(f)
        return _orig_build(x, w, ln_w, ln_b, outs, *ba, **bk)

    TL._build = poisoned_build

    def call(ar, kw):
        r = TL.ln_qkvgb_heads(*ar, **kw)
        assert r is not None, f"ln_qkvgb_heads declined: {dict(list(TL.REJECTS.items())[-3:])}"
        (q, k, v), g, b = r
        return [q, k, v, g, b], r

    def host(ts, S):
        out_h = []
        for t in ts:
            h = ttnn.to_torch(ttnn.typecast(t, ttnn.bfloat16) if t.dtype != ttnn.bfloat16 else t)
            if h.ndim == 4 and h.shape[2] == S + 32 and h.shape[3] == 32:
                h = h[:, :, :S, :]
            out_h.append(h)
        return out_h

    T._LEVERS, T._ALSO = lev[0]
    table = SUITES[a.suite]
    sel = a.configs.split(",") if a.configs else list(table.keys())
    ref_name = sel[0]
    base = {}
    res = out.setdefault("sweep", {})
    for cname in [c for _ in range(a.passes) for c in sel]:
        over = table[cname]
        saved = {k: getattr(TL, k) for k in over}
        for k, v in over.items():
            setattr(TL, k, v)
        TL._CACHE.clear()
        row = res.setdefault(cname, {"over": {k: str(v) for k, v in over.items()}})
        try:
            for ci, (ar, kw) in enumerate(caps):
                poison_next[0] = True
                o, owned = call(ar, kw); sync()
                poison_next[0] = False
                h = host(o, int(ar[0].shape[1]))
                if cname == ref_name and ci not in base:
                    base[ci] = h
                    row[f"c{ci}_equal"] = True
                else:
                    eq = all(torch.equal(x, y) for x, y in zip(h, base[ci]))
                    row[f"c{ci}_equal"] = bool(eq)
                    if not eq:
                        row[f"c{ci}_maxdiff"] = round(max(float((x.float() - y.float()).abs().max())
                                                          for x, y in zip(h, base[ci])), 6)
                free(owned)
                blocks = []
                with during(period=0.2) as clk:
                    for _ in range(a.reps):
                        sync(); t0 = time.perf_counter()
                        for _ in range(a.per):
                            o, owned = call(ar, kw)
                            free(owned)
                        sync(); blocks.append((time.perf_counter() - t0) / a.per * 1e3)
                row.setdefault(f"c{ci}_ms", []).append(round(statistics.median(blocks), 4))
                row.setdefault(f"c{ci}_clock", []).append(clk.line())
            print(cname, json.dumps(row), flush=True)
        except Exception as e:
            row["error"] = repr(e)[:400]
            print(cname, "ERROR", row["error"], flush=True)
        finally:
            poison_next[0] = False
            for k, v in saved.items():
                setattr(TL, k, v)
            TL._CACHE.clear()
        flush()

    out["loadavg_end"] = round(os.getloadavg()[0], 2)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
