#!/usr/bin/env python3
"""Full verification suite for bzx-dit-grid (dit_gres_96 + dit_fc12g_b2a_96 + gated screen)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = "/home/ttuser/tt-bio-dev/env/bin/python3"


def _cif_hash(struct_dir: Path):
    cifs = sorted(struct_dir.rglob("*.cif"))
    if not cifs:
        return None, None
    b = cifs[0].read_bytes()
    return hashlib.sha256(b).hexdigest()[:16], str(cifs[0])


def run_worker(args):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "perf"))
    sys.path.insert(0, str(ROOT / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(ROOT / "perf" / "other512"))

    from tt_bio.boltz2 import BH_LEVERS_NORMAL, BH_LEVERS_FAST
    base = BH_LEVERS_FAST if args.fast else BH_LEVERS_NORMAL
    drop = set(x for x in args.drop.split(",") if x)
    add = set(x for x in args.add.split(",") if x)
    levs = (base - drop) | add
    os.environ["TT_BIO_LEVERS"] = ",".join(sorted(levs))

    import tt_bio.tenstorrent as T
    from tt_bio import dit_mcast
    import tt_baseline as B
    import clocksample
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor

    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    B.SAMPLING_STEPS = 200
    B.RECYCLING_STEPS = 3
    patch_boltz2_cfg(diffusion_trace=True)

    fixdir = ROOT / "perf" / "size512" / "fixtures"
    msa_dir = ROOT / f".msa_xmodel_boltz2_{args.size}"
    one_fold, meta, state = B.build_fold(
        "boltz2", msa_dir,
        fixdir / f"cdk2x2_{args.size}.yaml",
        fixdir / f"cdk2x2_{args.size}.a3m",
        fast=args.fast, trace=True, recycling_steps=3,
    )[:3]
    struct_dir = Path(meta["struct_dir"])

    # Cold fold (compile + trace capture)
    dit_mcast.STATS_GRES[:] = [0, 0]
    dit_mcast.STATS_FUSED[:] = [0, 0]
    t_cold, _ = one_fold()
    cold_stats = {"gres": list(dit_mcast.STATS_GRES), "fused": list(dit_mcast.STATS_FUSED)}

    warm = []
    for k in range(args.warm):
        dit_mcast.STATS_GRES[:] = [0, 0]
        dit_mcast.STATS_FUSED[:] = [0, 0]
        load_pre = [float(x) for x in open("/proc/loadavg").read().split()[:3]]
        with clocksample.during(period=0.25) as clk:
            dt, metrics = one_fold()
        load_post = [float(x) for x in open("/proc/loadavg").read().split()[:3]]
        h, cifp = _cif_hash(struct_dir)
        saved_cif = None
        if args.save_cif and k == 0 and cifp:
            Path(args.save_cif).write_bytes(Path(cifp).read_bytes())
            saved_cif = args.save_cif
        clk_s = clk.summary().get(0)
        plddt = None
        conf = None
        if isinstance(metrics, dict):
            if "complex_plddt" in metrics:
                plddt = round(float(metrics["complex_plddt"]), 6)
            if "confidence_score" in metrics:
                conf = round(float(metrics["confidence_score"]), 6)
        warm.append({
            "dt": round(float(dt), 5),
            "digest": h,
            "clk": clk_s,
            "load_pre": load_pre,
            "load_post": load_post,
            "gres": list(dit_mcast.STATS_GRES),
            "fused": list(dit_mcast.STATS_FUSED),
            "plddt": plddt,
            "conf": conf,
            "saved_cif": saved_cif,
        })

    out = {
        "arm": args.arm,
        "size": args.size,
        "fast": args.fast,
        "drop": sorted(drop),
        "add": sorted(add),
        "cold_s": round(float(t_cold), 4),
        "cold_stats": cold_stats,
        "warm": warm,
    }
    print("RESULT_JSON:" + json.dumps(out), flush=True)


def _call_worker(arm, *, size=512, fast=False, drop="", add="", warm=2, save_cif=""):
    cmd = [
        PY, str(Path(__file__).resolve()), "worker",
        "--arm", arm, "--size", str(size), "--warm", str(warm),
        "--drop", drop, "--add", add,
    ]
    if fast:
        cmd.append("--fast")
    if save_cif:
        cmd += ["--save-cif", save_cif]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError(f"worker failed rc={p.returncode}\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")


def run_abba(args):
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    load1 = float(open("/proc/loadavg").read().split()[0])
    if args.max_load > 0 and load1 >= args.max_load:
        print(f"ABBA REJECTED: load1={load1:.2f} >= {args.max_load:.2f}", flush=True)
        raise SystemExit(76)

    # 6 interleaved ABBA pairs: A B B A | A B B A | A B B A
    order = ["OFF", "ON", "ON", "OFF"] * 3
    recs = []
    for idx, arm in enumerate(order):
        drop = "dit_gres_96,dit_fc12g_b2a_96" if arm == "OFF" else ""
        r = _call_worker(f"{arm}_{idx}", size=512, fast=False, drop=drop, warm=2)
        recs.append({"idx": idx, "arm": arm, **r})
        dts = [w["dt"] for w in r["warm"]]
        digs = [w["digest"] for w in r["warm"]]
        clks = [w["clk"]["median"] if w["clk"] else None for w in r["warm"]]
        lds = [w["load_pre"][0] for w in r["warm"]]
        print(f"ABBA [{idx+1}/12] {arm:3s}: warm={dts} dig={digs} clk_med={clks} load={lds}", flush=True)

    # Pair them: (0,1), (3,2), (4,5), (7,6), (8,9), (11,10)
    pairs = []
    for base_i in (0, 4, 8):
        for off_i, on_i in ((base_i, base_i + 1), (base_i + 3, base_i + 2)):
            t_off = st.median([w["dt"] for w in recs[off_i]["warm"]])
            t_on = st.median([w["dt"] for w in recs[on_i]["warm"]])
            pairs.append({
                "off_idx": off_i, "on_idx": on_i,
                "off_s": round(t_off, 5), "on_s": round(t_on, 5),
                "delta_s": round(t_on - t_off, 5),
            })

    # Also 2-pair split: gres_only vs both
    split = []
    for i in range(2):
        r_g = _call_worker(f"GRES_{i}", size=512, drop="dit_fc12g_b2a_96", warm=2)
        r_b = _call_worker(f"BOTH_{i}", size=512, drop="", warm=2)
        split.append({"gres_only": r_g, "both": r_b})
        dg = [w["dt"] for w in r_g["warm"]]
        db = [w["dt"] for w in r_b["warm"]]
        print(f"SPLIT [{i+1}/2]: gres={dg} both={db}", flush=True)

    all_digs = sorted(set(w["digest"] for r in recs for w in r["warm"]))
    clk_meds = [w["clk"]["median"] for r in recs for w in r["warm"] if w["clk"]]
    clk_mins = [w["clk"]["min"] for r in recs for w in r["warm"] if w["clk"]]
    loads = [w["load_pre"][0] for r in recs for w in r["warm"]]
    summary = {
        "commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "pairs": pairs,
        "median_off_s": round(st.median([p["off_s"] for p in pairs]), 5),
        "median_on_s": round(st.median([p["on_s"] for p in pairs]), 5),
        "median_delta_s": round(st.median([p["delta_s"] for p in pairs]), 5),
        "neg_pairs": sum(1 for p in pairs if p["delta_s"] < 0),
        "aiclk_median_mhz": int(st.median(clk_meds)) if clk_meds else None,
        "aiclk_min_mhz": min(clk_mins) if clk_mins else None,
        "max_load1": round(max(loads), 2) if loads else None,
        "unique_digests": all_digs,
        "bit_exact": len(all_digs) == 1,
        "records": recs,
        "split": split,
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print("ABBA SUMMARY:", json.dumps({k: v for k, v in summary.items() if k not in ("records", "split")}), flush=True)


def run_smokes(args):
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cases = [
        ("256_normal", 256, False),
        ("507_normal", 507, False),
        ("512_normal", 512, False),
        ("512_fast", 512, True),
        ("768_normal", 768, False),
        ("1024_normal", 1024, False),
    ]
    if args.cases:
        keep = set(args.cases.split(","))
        cases = [c for c in cases if c[0] in keep]
    res = {}
    for name, sz, fast in cases:
        r_off = _call_worker(f"{name}_off", size=sz, fast=fast, drop="dit_gres_96,dit_fc12g_b2a_96", warm=1)
        r_on = _call_worker(f"{name}_on", size=sz, fast=fast, drop="", warm=1)
        w_off = r_off["warm"][0]
        w_on = r_on["warm"][0]
        d_off = w_off["digest"]
        d_on = w_on["digest"]
        res[name] = {
            "off_s": w_off["dt"],
            "on_s": w_on["dt"],
            "delta_s": round(w_on["dt"] - w_off["dt"], 5),
            "off_dig": d_off, "on_dig": d_on, "bit_exact": d_off == d_on,
            "on_gres": w_on["gres"], "on_fused": w_on["fused"],
            "off_clk": w_off["clk"], "on_clk": w_on["clk"],
        }
        print(f"SMOKE {name:12s}: bit_exact={d_off==d_on} off={w_off['dt']:.3f}s on={w_on['dt']:.3f}s gres={w_on['gres']} fused={w_on['fused']}", flush=True)
    out_path.write_text(json.dumps(res, indent=2))


def _kabsch_rmsd(A, B):
    import numpy as np
    if len(A) == 0 or A.shape != B.shape:
        return None
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(Ac.T @ Bc)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    diff = (Ac @ R.T) - Bc
    return round(float(np.sqrt((diff ** 2).sum(1).mean())), 4)


def _ca_rmsd_split(cif_a: str, cif_b: str):
    import numpy as np
    def coords(path):
        pts, chains = [], []
        for ln in Path(path).read_text().splitlines():
            if ln.startswith("ATOM"):
                toks = ln.split()
                if len(toks) > 13 and toks[3] == "CA":
                    pts.append([float(toks[10]), float(toks[11]), float(toks[12])])
                    chains.append(toks[6])
        return np.array(pts, dtype=np.float64), chains
    A, cA = coords(cif_a)
    B, cB = coords(cif_b)
    whole = _kabsch_rmsd(A, B)
    uniq = []
    for c in cA:
        if c not in uniq:
            uniq.append(c)
    per_chain = {}
    for c in uniq:
        idx = [i for i, x in enumerate(cA) if x == c]
        per_chain[c] = _kabsch_rmsd(A[idx], B[idx])
    return {"whole": whole, "per_chain": per_chain}


def run_gated(args):
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    load1 = float(open("/proc/loadavg").read().split()[0])
    if args.max_load > 0 and load1 >= args.max_load:
        print(f"GATED REJECTED: load1={load1:.2f} >= {args.max_load:.2f}", flush=True)
        raise SystemExit(76)

    cif_dir = out_path.parent / "gated_cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)
    arms = [
        ("base_96", ""),
        ("f32", "dit_fc12g_f32"),
        ("fpu", "dit_fc12g_fpu"),
        ("lofi", "dit_lofi"),
        ("fpu_lofi", "dit_fc12g_fpu,dit_lofi"),
    ]
    res = {}
    base_cif = str(cif_dir / "base_96.cif")
    for name, add in arms:
        cp = str(cif_dir / f"{name}.cif")
        r = _call_worker(name, size=512, fast=False, add=add, warm=3, save_cif=cp)
        med_s = round(st.median([w["dt"] for w in r["warm"]]), 5)
        rmsd = {"whole": 0.0, "per_chain": {}} if name == "base_96" else _ca_rmsd_split(base_cif, cp)
        clks = [w["clk"]["median"] if w["clk"] else None for w in r["warm"]]
        res[name] = {
            "add": add,
            "median_s": med_s,
            "delta_vs_base96_s": round(med_s - res["base_96"]["median_s"], 5) if "base_96" in res else 0.0,
            "warm_s": [w["dt"] for w in r["warm"]],
            "clk": [w["clk"] for w in r["warm"]],
            "load_pre": [w["load_pre"][0] for w in r["warm"]],
            "digest": r["warm"][0]["digest"],
            "plddt": r["warm"][0]["plddt"],
            "conf": r["warm"][0]["conf"],
            "ca_rmsd_vs_base96": rmsd,
        }
        print(f"GATED {name:10s}: med={med_s:.4f}s d={res[name]['delta_vs_base96_s']:+.4f}s rmsd={rmsd} plddt={res[name]['plddt']} clk={clks}", flush=True)
    out_path.write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--arm", required=True)
    w.add_argument("--size", type=int, default=512)
    w.add_argument("--fast", action="store_true")
    w.add_argument("--drop", default="")
    w.add_argument("--add", default="")
    w.add_argument("--warm", type=int, default=2)
    w.add_argument("--save-cif", default="")

    a = sub.add_parser("abba")
    a.add_argument("--out", required=True)
    a.add_argument("--max-load", type=float, default=2.0)

    s = sub.add_parser("smokes")
    s.add_argument("--out", required=True)
    s.add_argument("--cases", default="", help="comma list of case names, default all")

    g = sub.add_parser("gated")
    g.add_argument("--out", required=True)
    g.add_argument("--max-load", type=float, default=2.0)

    args = ap.parse_args()
    {"worker": run_worker, "abba": run_abba, "smokes": run_smokes, "gated": run_gated}[args.cmd](args)


if __name__ == "__main__":
    main()
