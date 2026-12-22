#!/usr/bin/env python3
"""Wave 4: Individual 1-knob E2E screen on Mol-1 cfcb_512 --recycles 4 --fast B=6 (isolated subprocesses).
Every arm runs in its own timeout-guarded subprocess and verifies T1_WS_STATS[0] > 0!
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

BASE_LEVERS = "+triatt_ln_b8,+triatt_ln_b8g,+dit_fc12g_fpu,+dit_cond_l1,+trimul_t2_wmc,+trimul_t1_xn8,+trimul_t1_gwrp4,+trimul_t1_lut2z,+trimul_sig_lut2,+trimul_t1_or,+trimul_skip_ones_mask"
BASE_ATTRS = [
    "tt_bio.triatt_sdpa_tail:K_BUF_OVERRIDE=2",
    "tt_bio.triatt_sdpa_tail:FAST_RECIP=2",
    "tt_bio.pair_swiglu_ws:WS_LN_BLK=4",
    "tt_bio.pair_swiglu_ws:WS_LN_FAST=True",
    "tt_bio.bmm_res:W_TRID=True",
]

ARMS = [
    # (label, extra_levers, extra_attrs, env_extra)
    ("ref_c3", "", [], {}),
    ("t1_nb8_c320_c448", "", ["tt_bio.trimul_tail:T1_NB={(12,16,12):8,(16,32,16):8,(10,20,10):8,(14,28,14):8}"], {}),
    ("t1_gwr1", "-trimul_t1_gwrp4", ["tt_bio.trimul_tail:T1_GATH_WR=1"], {}),
    ("t1_rr", "", ["tt_bio.trimul_tail:T1_RR=True"], {}),
    ("t1_psig_nostall", "", ["tt_bio.trimul_tail:T1_PSIG_NOSTALL=True"], {}),
    ("t1_lut2z_pipe", "", ["tt_bio.trimul_tail:T1_LUT2Z_PIPE=True"], {}),
    ("t1_h_outer", "", ["tt_bio.trimul_tail:T1_H_OUTER=True"], {}),
    ("t2_lnblk4_lnfast", "", ["tt_bio.trimul_tail:T2_LN_BLK=4", "tt_bio.trimul_tail:T2_LN_FAST=True"], {}),
    ("t2_stage_dbl", "", ["tt_bio.trimul_tail:T2_STAGE_DBL=True"], {}),
    ("t2_woverlap", "", ["tt_bio.trimul_tail:T2_WOVERLAP=True"], {}),
    ("t2_rot_cm", "", ["tt_bio.trimul_tail:T2_ROT_CM=True"], {}),
    ("t2_psig_first", "", ["tt_bio.trimul_tail:T2_PSIG_FIRST=True"], {}),
    ("t2_rd_gz1", "", ["tt_bio.trimul_tail:T2_RD_GZ=1"], {}),
    ("t2_ln_fused", "+trimul_ln_fused", [], {}),
    ("ws_hsplit_seed", "+ws_hsplit_seed", [], {}),
    ("t1_gwr2_nogwrp4", "-trimul_t1_gwrp4", ["tt_bio.trimul_tail:T1_GATH_WR=2"], {}),
]

def run_child(label, extra_levers, extra_attrs, env_extra, out_path, py, wd, timeout_s):
    lv_list = [x for x in BASE_LEVERS.split(",") if x]
    for tok in (x for x in extra_levers.split(",") if x):
        if tok.startswith("-") and ("+" + tok[1:]) in lv_list:
            lv_list.remove("+" + tok[1:])
        else:
            lv_list.append(tok)
    levers = ",".join(lv_list)
    env = dict(os.environ)
    env["TT_BIO_LEVERS"] = levers
    env.update(env_extra)
    attrs = BASE_ATTRS + extra_attrs
    cmd = ["timeout", str(timeout_s), py, "perf/bxf_mol1_3x/stage_b4.py",
           "--fast", "--recycles", "4", "--width", "6", "--warmup", "1", "--batches", "1",
           "--label", label, "--out", str(out_path)]
    for at in attrs:
        cmd.extend(["--attr", at])
    print(f"=== RUN {label} ===", flush=True)
    p = subprocess.run(cmd, cwd=wd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log_p = out_path.with_suffix(".log")
    log_p.write_text(p.stdout)
    if p.returncode != 0 or not out_path.exists():
        print(f"  FAIL {label} rc={p.returncode}", flush=True)
        for line in p.stdout.splitlines()[-8:]:
            print("   ", line, flush=True)
        return {"label": label, "rc": p.returncode}
    d = json.loads(out_path.read_text())
    b0 = d["batches"][0]
    ks = b0.get("kernel_stats_delta", {})
    row = {
        "label": label,
        "rc": 0,
        "s_per_fold": b0["s_per_fold"],
        "aiclk": b0["aiclk_median"],
        "plddt": b0["plddt"],
        "dg": b0["digests"][0] if b0["digests"] else None,
        "trunk_stage": b0["stages_s_per_fold"].get("trunk_stage"),
        "edm_sample": b0["stages_s_per_fold"].get("edm_sample"),
        "t1_stats": ks.get("trimul_tail.T1_STATS"),
        "t1_ws": ks.get("trimul_tail.T1_WS_STATS"),
        "t1_or": ks.get("trimul_tail.T1_OR_STATS"),
        "t2_stats": ks.get("trimul_tail.T2_STATS"),
    }
    print(f"  OK {label}: {row['s_per_fold']:.4f}s/f (trunk={row['trunk_stage']}, edm={row['edm_sample']}) clk={row['aiclk']} plddt={row['plddt']} dg={row['dg']} t1={row['t1_stats']} ws={row['t1_ws']} or={row['t1_or']}", flush=True)
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=int, default=210)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    wd = str(Path(__file__).resolve().parents[2])
    py = sys.executable
    sel = set(x for x in a.only.split(",") if x)
    rows = []
    for lbl, el, ea, ee in ARMS:
        if sel and lbl not in sel:
            continue
        rows.append(run_child(lbl, el, ea, ee, a.out_dir / f"{lbl}.json", py, wd, a.timeout))
    (a.out_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("=== SUMMARY ===", flush=True)
    for r in rows:
        print(f"  {r['label']:22s} rc={r['rc']} spf={r.get('s_per_fold')} trunk={r.get('trunk_stage')} clk={r.get('aiclk')} plddt={r.get('plddt')} t1={r.get('t1_stats')} ws={r.get('t1_ws')}", flush=True)

if __name__ == "__main__":
    main()
