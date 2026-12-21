#!/usr/bin/env python3
"""Run isolated cfcb_512 --fast (3 recycles, 200 steps, 1 sample) candidate screen on one BH chip."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _child(args):
    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    if args.levers:
        os.environ["TT_BIO_LEVERS"] = args.levers
    else:
        os.environ.pop("TT_BIO_LEVERS", None)

    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    # Apply module attribute overrides BEFORE model build
    applied_attrs = {}
    for spec in args.attr:
        mod_name, rest = spec.split(":", 1)
        attr_name, val_s = rest.split("=", 1)
        mod = __import__(mod_name, fromlist=[attr_name])
        val = eval(val_s, {"__builtins__": {}}, {"True": True, "False": False, "None": None})
        setattr(mod, attr_name, val)
        applied_attrs[f"{mod_name}.{attr_name}"] = val

    import ttnn
    import tt_bio.tenstorrent as T
    import tt_bio.bmm_res as BR
    import tt_bio.pair_ln as PLN
    import tt_bio.triatt_ln as TLN
    import tt_bio.triatt_sdpa_tail as TST
    import tt_bio.trimul_tail as TT
    import tt_bio.dit_mcast as DM
    import tt_baseline as B
    import clocksample

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{args.target}_{args.size}.yaml", fixdir / f"{args.target}_{args.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_scr_mol1_{args.size}_c{_c}"
    one_fold, meta, state = B.build_fold(
        "mol1", msa_dir, tgt, a3m, fast=args.fast, instrument=False,
        recycling_steps=args.recycles, samples=args.samples)[:3]
    m = state.model
    dev = m.diffusion.dev
    struct_dir = Path(meta["struct_dir"])

    # Cold run (discarded)
    t_c0 = time.perf_counter()
    one_fold()
    ttnn.synchronize_device(dev)
    cold_s = round(time.perf_counter() - t_c0, 3)

    # Zero reach counters before warm reps
    for lst in (DM.STATS_GRES, DM.STATS_FUSED, DM.STATS_QKVG, BR.STATS, PLN.STATS,
                TLN.STATS, TST.STATS, TT.T1_STATS, TT.T1_WS_STATS, TT.T2_STATS):
        if isinstance(lst, list):
            for idx in range(len(lst)):
                lst[idx] = 0

    reps = []
    for i in range(args.repeat):
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            fold_s, res = one_fold()
            ttnn.synchronize_device(dev)
            wall = time.perf_counter() - t0
        sm = clk.summary()
        node = next(iter(sm.values())) if sm else {}
        cifs = sorted(struct_dir.rglob("*.cif"))
        dg = hashlib.sha256(cifs[0].read_bytes()).hexdigest()[:16] if cifs else None
        reps.append({
            "rep": i,
            "wall_s": round(wall, 4),
            "fold_s": round(fold_s, 4),
            "aiclk_med": node.get("median"),
            "aiclk_min": node.get("min"),
            "plddt": res.get("plddt") if isinstance(res, dict) else None,
            "ptm": res.get("ptm") if isinstance(res, dict) else None,
            "cif_sha": dg,
            "loadavg": [round(x, 2) for x in os.getloadavg()],
        })

    med_wall = statistics.median(r["wall_s"] for r in reps)
    med_clk = statistics.median(r["aiclk_med"] for r in reps if r["aiclk_med"] is not None)
    min_clk = min((r["aiclk_min"] for r in reps if r["aiclk_min"] is not None), default=None)
    # Check dit_mcast stats per fold (divide by repeat)
    rec = {
        "label": args.label,
        "levers_env": args.levers,
        "attrs": applied_attrs,
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "cold_s": cold_s,
        "median_s": round(med_wall, 4),
        "ratio_vs_a100_5p5299": round(4.0 * 5.5299 / med_wall, 3),
        "aiclk_med": med_clk,
        "aiclk_min": min_clk,
        "plddt": reps[-1]["plddt"],
        "ptm": reps[-1]["ptm"],
        "cif_sha": reps[-1]["cif_sha"],
        "dit_dtype": str(getattr(m.diffusion, "_dit_dtype", None)),
        "dit_lp": None if getattr(m.diffusion, "_dit_lp", None) is None else str(m.diffusion._dit_lp),
        "dit_gres_per_fold": [round(x / args.repeat, 1) for x in DM.STATS_GRES],
        "dit_fused_per_fold": [round(x / args.repeat, 1) for x in DM.STATS_FUSED],
        "dit_qkvg_per_fold": [round(x / args.repeat, 1) for x in DM.STATS_QKVG],
        "t1_stats_per_fold": [round(x / args.repeat, 1) for x in TT.T1_STATS],
        "t1_ws_per_fold": [round(x / args.repeat, 1) for x in TT.T1_WS_STATS],
        "t2_stats_per_fold": [round(x / args.repeat, 1) for x in TT.T2_STATS],
        "pln_stats_per_fold": [round(x / args.repeat, 1) for x in PLN.STATS],
        "bres_stats_per_fold": [round(x / args.repeat, 1) for x in BR.STATS],
        "tln_stats_per_fold": [round(x / args.repeat, 1) for x in TLN.STATS],
        "tst_stats_per_fold": [round(x / args.repeat, 1) for x in TST.STATS],
        "active_levers_512": sorted(m._levers | getattr(m, "_size_levers", frozenset())),
        "reps": reps,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"[{args.label}] med={rec['median_s']:.4f}s ({rec['ratio_vs_a100_5p5299']}x) "
          f"clk={med_clk}/{min_clk} plddt={rec['plddt']} sha={rec['cif_sha']} "
          f"gres={rec['dit_gres_per_fold']} fc12g={rec['dit_fused_per_fold']} "
          f"t1ws={rec['t1_ws_per_fold']} pln={rec['pln_stats_per_fold']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--label", default="cand")
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default="")
    ap.add_argument("--attr", action="append", default=[])
    ap.add_argument("--spec", type=Path, default=None, help="JSON list of candidate dicts")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    if a.child:
        _child(a)
        return

    cands = json.loads(a.spec.read_text())
    results = []
    out_dir = a.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in cands:
        lbl = c["label"]
        c_out = out_dir / f"{lbl}.json"
        cmd = [
            sys.executable, str(Path(__file__).resolve()), "--child",
            "--label", lbl, "--target", a.target, "--size", str(a.size),
            "--recycles", str(a.recycles), "--samples", str(a.samples),
            "--repeat", str(a.repeat), "--out", str(c_out),
        ]
        if a.fast:
            cmd.append("--fast")
        if c.get("levers"):
            cmd += [f"--levers={c['levers']}"]
        for at in c.get("attrs", []):
            cmd += ["--attr", at]
        to = int(c.get("timeout", a.timeout))
        print(f"=== RUN {lbl} (timeout {to}s) ===", flush=True)
        t0 = time.perf_counter()
        try:
            cp = subprocess.run(cmd, timeout=to)
            rc = cp.returncode
        except subprocess.TimeoutExpired:
            rc = -9
            print(f"[{lbl}] TIMEOUT after {to}s", flush=True)
        dt = round(time.perf_counter() - t0, 1)
        if rc == 0 and c_out.exists():
            rec = json.loads(c_out.read_text())
            rec["rc"] = 0
            rec["elapsed_s"] = dt
            results.append(rec)
        else:
            results.append({"label": lbl, "rc": rc, "elapsed_s": dt})
        a.out.write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== SCREEN SUMMARY ===", flush=True)
    for r in results:
        if r.get("rc") == 0:
            print(f"  {r['label']:22s} {r['median_s']:7.4f}s ({r['ratio_vs_a100_5p5299']:.3f}x) "
                  f"clk={r['aiclk_med']}/{r['aiclk_min']} plddt={r['plddt']} sha={r['cif_sha']} "
                  f"gres={r['dit_gres_per_fold']} fc12g={r['dit_fused_per_fold']}", flush=True)
        else:
            print(f"  {r['label']:22s} FAILED rc={r.get('rc')} elapsed={r.get('elapsed_s')}s", flush=True)


if __name__ == "__main__":
    main()
