"""Served-path rate cell for OpenFold3: the real controller and the real worker loop, on one card.

`rate.py` hands `_WorkerState` a whole job list, which no served worker ever receives: the loop leases one job
at a time. This cell runs what serving runs. A `ControllerServer` sits in this process on loopback, ONE worker
subprocess runs `run_worker_loop` from --tree against it, and one run of N distinct targets is submitted. Each
job's completion time is the controller's own `updated_at` for it. The rate is (end of the last job - end of
job 1) / (N - 1), because job 1 pays the model's compiles. Every job's ATOM/HETATM records are hashed from the
outputs the worker sent back, so two trees can be checked for identical structures target by target.

The lookahead lease is code, not a flag: run this once per tree, A/B/B/A, and compare.
Usage: served_rate.py --tree T --inputs a,b,c,... --card 1 [--fast] --out x.json
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True, help="comma list of <data>/inputs/<name>.yaml stems, all distinct")
    ap.add_argument("--card", type=int, required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=3000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "perf"))
    import clocksample
    from tt_bio.host_controller import ControllerServer
    from tt_bio.main import _resolve_sampling_steps
    assert Path(sys.modules["tt_bio.host_controller"].__file__).resolve().is_relative_to(tree)

    names = a.inputs.split(",")
    assert len(set(names)) == len(names) >= 3, "need >= 3 distinct targets"
    work = Path(tempfile.mkdtemp(prefix="of3-served-"))
    server = ControllerServer(0, work / "c.sqlite3")
    server.serve_in_background()
    url = f"http://127.0.0.1:{server.port}"
    info = {"worker_id": f"served-c{a.card}", "host": os.uname().nodename, "accelerator": "tenstorrent",
            "device_id": a.card, "label": f"served-c{a.card}", "model": None, "warm": None}
    code = ("import json, sys; sys.path.insert(0, %r); from tt_bio.worker import run_worker_loop; "
            "run_worker_loop(%r, json.loads(%r))" % (str(tree), url, json.dumps(info)))
    env = dict(os.environ, PYTHONPATH=str(tree))
    log = open(a.out.with_suffix(".worker.log"), "w")
    worker = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=log, stderr=subprocess.STDOUT)

    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=a.samples, seed=101,
               trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    jobs = [{"id": n, "name": f"{n}.yaml",
             "input_b64": base64.b64encode((a.data / "inputs" / f"{n}.yaml").read_bytes()).decode()}
            for n in names]
    store = server.store
    rec = {"tree": str(tree), "sha": subprocess.run(["git", "-C", str(tree), "rev-parse", "--short", "HEAD"],
                                                    capture_output=True, text=True).stdout.strip(),
           "fast": a.fast, "samples": a.samples, "inputs": names, "card": a.card,
           "host": os.uname().nodename, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        with clocksample.during(period=1.0) as clk:
            t_submit = time.time()
            store.create_run({"run_id": "r", "data": str(work), "out_dir": str(work / "o"),
                              "result_dir": str(work / "r"), "owner": "cell", "config": cfg, "jobs": jobs})
            deadline = time.monotonic() + a.timeout
            while True:
                with store._connect() as conn:
                    rows = conn.execute("SELECT job_id, status, updated_at, attempts, result_json "
                                        "FROM jobs WHERE run_id='r'").fetchall()
                if all(r["status"] not in ("pending", "running") for r in rows):
                    break
                if worker.poll() is not None:
                    raise SystemExit(f"worker exited rc={worker.returncode}; see {log.name}")
                if time.monotonic() > deadline:
                    raise SystemExit("timeout")
                time.sleep(0.5)
        done = sorted(rows, key=lambda r: r["updated_at"])
        folds = []
        for r in done:
            out = store.job_outputs("r", r["job_id"])
            h = hashlib.sha256()
            for fn in sorted(k for k in out if k.endswith(".cif")):
                b = base64.b64decode(out[fn])
                h.update(b"".join(ln for ln in b.splitlines(True) if ln.startswith((b"ATOM", b"HETATM"))))
            res = json.loads(r["result_json"] or "{}")
            folds.append({"job": r["job_id"], "status": r["status"], "attempts": r["attempts"],
                          "end_s": round(r["updated_at"] - t_submit, 3), "runtime_s": res.get("runtime_s"),
                          "atoms": h.hexdigest()[:16]})
        ok = all(f["status"] == "ok" for f in folds)
        rate = (folds[-1]["end_s"] - folds[0]["end_s"]) / (len(folds) - 1)
        cs = clk.summary().get(0) or {}
        rec.update(folds=folds, ok=ok, rate_s=round(rate, 3), loadavg=os.getloadavg()[0],
                   aiclk={k: cs.get(k) for k in ("median", "min", "max", "n")})
        print(f"[served] {rec['sha']} {'fast' if a.fast else 'normal'} RATE {rate:.3f} s/fold ok={ok} "
              f"aiclk {cs.get('median')} load {os.getloadavg()[0]:.1f}", flush=True)
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=60)
        except subprocess.TimeoutExpired:
            worker.kill()
        server.shutdown()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
