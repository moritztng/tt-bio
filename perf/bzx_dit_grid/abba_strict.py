#!/usr/bin/env python3
"""Strict load-gated ABBA for dit_gres_96 + dit_fc12g_b2a_96 on the page cell (cdk2x2_512).

One leg per invocation (so benchlock is held per leg, not for hours):

    abba_strict.py leg --arm OFF|BOTH|GRES --dir <outdir>
    abba_strict.py summarize --dir <outdir> --out <json>

A leg is accepted only if, for all of its warm folds,
    max(load_pre[0], load_post[0]) < --max-load  and  AICLK median >= --min-clk.
A rejected leg exits 76 (shell retries it); its record is still appended, marked.
One CIF per arm is kept so the structure move can be priced against the 0.60 A bar.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = "/home/ttuser/tt-bio-dev/env/bin/python3"
DROP = {"OFF": "dit_gres_96,dit_fc12g_b2a_96", "GRES": "dit_fc12g_b2a_96", "BOTH": ""}


def log(m):
    print("[" + time.strftime("%H:%M:%S") + "] " + m, flush=True)


def load1():
    return float(open("/proc/loadavg").read().split()[0])


def wait_quiet(thr, timeout_s):
    t0 = time.time()
    while True:
        l = load1()
        if l < thr:
            return l
        if time.time() - t0 > timeout_s:
            log("quiet-wait TIMEOUT after %ds, load1=%.2f" % (int(time.time() - t0), l))
            return None
        time.sleep(20)


def run_worker(arm, tag, warm, save_cif):
    cmd = [PY, str(HERE / "verify_suite.py"), "worker", "--arm", tag,
           "--size", "512", "--warm", str(warm), "--drop", DROP[arm], "--add", ""]
    if save_cif:
        cmd += ["--save-cif", save_cif]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    log("leg FAILED rc=%s: %s %s" % (p.returncode, p.stdout[-800:], p.stderr[-800:]))
    return None


def leg_clean(r, max_load, min_clk):
    for w in r["warm"]:
        ld = max(w["load_pre"][0], w["load_post"][0])
        if ld >= max_load:
            return False, "load %.2f" % ld
        if not w["clk"] or w["clk"]["median"] < min_clk:
            return False, "clk %s" % (w["clk"]["median"] if w["clk"] else None)
    return True, "clean"


def cmd_leg(args):
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    legs = d / "legs.jsonl"
    n = sum(1 for _ in open(legs)) if legs.exists() else 0
    cifdir = d / "cifs"
    cifdir.mkdir(exist_ok=True)
    cif_path = cifdir / (args.arm.lower() + ".cif")
    l = wait_quiet(args.max_load, args.quiet_wait_s)
    if l is None:
        raise SystemExit(76)
    tag = "%s_%d" % (args.arm, n)
    log("%s: start at load1=%.2f" % (tag, l))
    r = run_worker(args.arm, tag, args.warm, "" if cif_path.exists() else str(cif_path))
    if r is None:
        raise SystemExit(1)
    ok, why = leg_clean(r, args.max_load, args.min_clk)
    rec = dict({"seq": n, "arm": args.arm, "accepted": ok, "why": why,
                "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, **r)
    with open(legs, "a") as f:
        f.write(json.dumps(rec) + "\n")
    dts = [w["dt"] for w in r["warm"]]
    clks = [w["clk"]["median"] if w["clk"] else None for w in r["warm"]]
    lds = [round(max(w["load_pre"][0], w["load_post"][0]), 2) for w in r["warm"]]
    log("%s: accepted=%s (%s) dt=%s clk=%s load=%s dig=%s plddt=%s" %
        (tag, ok, why, dts, clks, lds, r["warm"][0]["digest"], r["warm"][0]["plddt"]))
    if not ok:
        if cif_path.exists() and not cif_path.stat().st_size:
            cif_path.unlink()
        raise SystemExit(76)


def ca_coords(path):
    import numpy as np
    hdr, out = [], []
    for line in open(path):
        if line.startswith("_atom_site."):
            hdr.append(line.strip().split(".", 1)[1])
        elif line.startswith(("ATOM", "HETATM")) and hdr:
            d = dict(zip(hdr, line.split()))
            if d.get("label_atom_id") == "CA":
                out.append([float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])])
    return np.array(out)


def kabsch(a, b):
    import numpy as np
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return round(float(np.sqrt(((a @ r - b) ** 2).sum(1).mean())), 4)


def cmd_summarize(args):
    d = Path(args.dir)
    legs = [json.loads(x) for x in open(d / "legs.jsonl")]
    acc = {"OFF": [], "BOTH": [], "GRES": []}
    rej = []
    for r in legs:
        (acc[r["arm"]] if r["accepted"] else rej).append(r)

    def med(recs):
        return [round(st.median([w["dt"] for w in r["warm"]]), 5) for r in recs]

    off_m, both_m, gres_m = med(acc["OFF"]), med(acc["BOTH"]), med(acc["GRES"])
    pairs = [round(b - o, 5) for o, b in zip(off_m, both_m)]
    warms = [w for a in acc.values() for r in a for w in r["warm"]]
    s = {
        "commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "gate": {"max_load": args.max_load, "min_clk": args.min_clk},
        "n_off": len(off_m), "n_both": len(both_m), "n_gres": len(gres_m),
        "off_leg_medians": off_m, "both_leg_medians": both_m, "gres_leg_medians": gres_m,
        "pair_deltas": pairs,
        "median_off_s": round(st.median(off_m), 5) if off_m else None,
        "median_both_s": round(st.median(both_m), 5) if both_m else None,
        "median_gres_s": round(st.median(gres_m), 5) if gres_m else None,
        "median_pair_delta_s": round(st.median(pairs), 5) if pairs else None,
        "both_minus_off_medians_s": (round(st.median(both_m) - st.median(off_m), 5)
                                     if off_m and both_m else None),
        "gres_minus_off_medians_s": (round(st.median(gres_m) - st.median(off_m), 5)
                                     if off_m and gres_m else None),
        "neg_pairs": sum(1 for p in pairs if p < 0),
        "aiclk_median_mhz": int(st.median([w["clk"]["median"] for w in warms if w["clk"]])) if warms else None,
        "aiclk_min_mhz": min([w["clk"]["min"] for w in warms if w["clk"]], default=None),
        "max_load1_accepted": max([max(w["load_pre"][0], w["load_post"][0]) for w in warms], default=None),
        "digests": dict((k, sorted(set(w["digest"] for r in v for w in r["warm"]))) for k, v in acc.items()),
        "plddt": dict((k, sorted(set(w["plddt"] for r in v for w in r["warm"]))) for k, v in acc.items()),
        "n_rejected": len(rej),
        "rejected_why": [r["arm"] + ":" + r["why"] for r in rej],
    }
    rm = {}
    try:
        cifdir = d / "cifs"
        base = ca_coords(str(cifdir / "off.cif"))
        h = len(base) // 2
        for name in ("both", "gres"):
            p = cifdir / (name + ".cif")
            if p.exists():
                o = ca_coords(str(p))
                rm[name] = {"all": kabsch(base, o), "first_half": kabsch(base[:h], o[:h]),
                            "second_half": kabsch(base[h:], o[h:]), "n_ca": int(len(base))}
    except Exception as e:  # noqa: BLE001
        rm["error"] = repr(e)
    s["ca_rmsd_vs_off"] = rm
    s["accepted_records"] = acc
    s["rejected_records"] = rej
    Path(args.out).write_text(json.dumps(s, indent=2))
    log("SUMMARY " + json.dumps(dict((k, v) for k, v in s.items() if not k.endswith("_records"))))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("leg", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True)
        p.add_argument("--max-load", type=float, default=2.0)
        p.add_argument("--min-clk", type=int, default=1300)
        if name == "leg":
            p.add_argument("--arm", required=True, choices=sorted(DROP))
            p.add_argument("--warm", type=int, default=3)
            p.add_argument("--quiet-wait-s", type=float, default=900)
        else:
            p.add_argument("--out", required=True)
    args = ap.parse_args()
    (cmd_leg if args.cmd == "leg" else cmd_summarize)(args)


if __name__ == "__main__":
    main()
