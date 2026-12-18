#!/usr/bin/env python3
"""Run perf/bmk/design_cell.py at a given git sha on one chip with live AICLK + load logging."""
import argparse, json, os, shutil, statistics, subprocess, sys, time
from pathlib import Path

WT = Path("/home/ttuser/.coworker/wt/spd-regress-bgx-pxd")
sys.path.insert(0, str(WT))
from perf.clocksample import during

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=("boltzgen", "pxdesign"))
ap.add_argument("--sha", required=True)
ap.add_argument("--repeat", type=int, default=4)
ap.add_argument("--levers", default=None)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

tmp_wt = Path("/tmp/spd-regress-bgx-pxd-bisect")
if a.sha == "HEAD":
    tree = WT
else:
    subprocess.run(["git", "-C", str(WT), "worktree", "remove", "--force", str(tmp_wt)],
                   stderr=subprocess.DEVNULL, check=False)
    shutil.rmtree(tmp_wt, ignore_errors=True)
    subprocess.run(["git", "-C", str(WT), "worktree", "add", "--detach", str(tmp_wt), a.sha], check=True)
    tree = tmp_wt

env = dict(os.environ)
env["PYTHONPATH"] = str(tree)
for k in ("TT_BIO_METAL_OVERLAY", "TT_METAL_RUNTIME_ROOT", "TT_METAL_HOME", "TT_METAL_DISABLE_PRECOMPILED_FW"):
    env.pop(k, None)
env["TT_VISIBLE_DEVICES"] = env.get("TT_VISIBLE_DEVICES", "1")
env["TT_BIO_LEASE_CARDS"] = env.get("TT_BIO_LEASE_CARDS", "1")
env["TT_BIO_LEASE_HOLDER"] = env.get("TT_BIO_LEASE_HOLDER", "worker:spd-regress-bgx-pxd")
if a.levers is not None:
    env["TT_BIO_LEVERS"] = a.levers

dev_idx = int(env["TT_VISIBLE_DEVICES"].split(",")[0])
a.out.parent.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, str(tree / "perf/bmk/design_cell.py"),
       "--model", a.model, "--repeat", str(a.repeat), "--out", str(a.out.resolve())]

t0 = time.time()
with during(period=1.0) as clk:
    rc = subprocess.run(cmd, cwd=str(tree), env=env).returncode
t1 = time.time()

clk_sum = clk.summary().get(dev_idx) or clk.summary().get(0) or {}
loads = sorted(clk.load) if clk.load else []
load_sum = {"min": loads[0], "median": loads[len(loads)//2], "max": loads[-1]} if loads else {}

if a.out.exists():
    d = json.loads(a.out.read_text())
else:
    d = {"ok": False, "errors": [f"no output, rc={rc}"]}
d["bisect_sha"] = a.sha
d["bisect_levers"] = a.levers
d["wall_s"] = round(t1 - t0, 2)
d["aiclk"] = clk_sum
d["loadavg"] = load_sum
a.out.write_text(json.dumps(d, indent=1))

if a.sha != "HEAD":
    subprocess.run(["git", "-C", str(WT), "worktree", "remove", "--force", str(tmp_wt)],
                   stderr=subprocess.DEVNULL, check=False)

print(f"BISECT {a.model} sha={a.sha} levers={a.levers} -> warm_median={d.get('warm_median_s')}s "
      f"spread={d.get('warm_spread_pct')}% aiclk={clk_sum} load={load_sum} ok={d.get('ok')}", flush=True)
sys.exit(rc)
