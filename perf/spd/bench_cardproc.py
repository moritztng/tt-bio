#!/usr/bin/env python3
"""bc4 concurproc: one card process per chip, N BindCraft 2 trajectory processes feeding it.

    bench_cardproc.py --out DIR --chip 1 --n 1 --seeds 101 --warm 3 [--bc2 ~/bcx_e2e/bc2]
    bench_cardproc.py --out DIR --chip 1 --n 2 --seeds 101,102 --warm 3

Starts `python -m tt_bio.bc2_cardproc serve` on the chip (taskset to --card-cores), then N copies of
`bench.py --model bindcraft2` with TT_BIO_BC2_CARDPROC=1 (each taskset to its own --traj-cores
group, each its own --out subdir and campaign seed). Every trajectory process writes the same
per-rep `ev=rep` records bench.py writes in-process; the card process writes one `ev=cardreq` per
request and `ev=cardsum` at exit. This driver writes `cardproc.jsonl`: `ev=launch` and one
`ev=cardproc` with the concurrent wall, the summed iterations and the card's busy fraction.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--chip", required=True, type=int)
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--seeds", default="101", help="one campaign seed per trajectory process")
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--inputs", default="80")
ap.add_argument("--bc2", type=Path, default=Path("~/bcx_e2e/bc2").expanduser())
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--card-cores", default="", help="taskset list for the card process, e.g. 0-3")
ap.add_argument("--traj-cores", default="", help="';'-separated taskset lists, one per trajectory process")
ap.add_argument("--share", type=int, default=None)
a, extra = ap.parse_known_args()
seeds = [int(s) for s in a.seeds.split(",")]
if len(seeds) != a.n:
    sys.exit(f"--seeds names {len(seeds)} seeds for --n {a.n}")
traj_cores = a.traj_cores.split(";") if a.traj_cores else [""] * a.n
a.out.mkdir(parents=True, exist_ok=True)
LOG = open(a.out / "cardproc.jsonl", "a")


def log(**kw):
    kw["t_unix"] = time.time()
    line = json.dumps(kw, default=str)
    LOG.write(line + "\n"); LOG.flush(); print(line, flush=True)


def ts(cores, argv):
    return (["taskset", "-c", cores] if cores else []) + argv


sock = str(a.out / "card.sock")
env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''}")
card_argv = ts(a.card_cores, [a.python, "-m", "tt_bio.bc2_cardproc", "serve", "--addr", sock,
                              "--clients", str(a.n), "--log", str(a.out / "card.jsonl"), "--chip", str(a.chip)]
               + (["--share", str(a.share)] if a.share else []))
sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
log(ev="launch", host=socket.gethostname(), sha=sha, n=a.n, seeds=seeds, chip=a.chip, card_argv=card_argv,
    loadavg=os.getloadavg(), extra=extra)
t0 = time.monotonic()
card = subprocess.Popen(card_argv, env=env, cwd=REPO, start_new_session=True,
                        stdout=open(a.out / "card.out", "a"), stderr=subprocess.STDOUT)
for _ in range(600):
    if Path(sock).exists() or card.poll() is not None:
        break
    time.sleep(0.1)
if card.poll() is not None:
    log(ev="cardproc", err=f"card process exited rc={card.returncode} before listening")
    sys.exit(1)
node_file = a.out / "card.node"
node_file.unlink(missing_ok=True)


def watch_node():
    """The /dev/tenstorrent node the card process opened (it opens at the first configure)."""
    while card.poll() is None:
        try:
            nodes = sorted({int(t.rsplit("/", 1)[1]) for t in
                            (os.readlink(f"/proc/{card.pid}/fd/{fd}") for fd in os.listdir(f"/proc/{card.pid}/fd"))
                            if t.startswith("/dev/tenstorrent/")})
        except OSError:
            nodes = []
        if nodes:
            node_file.write_text(" ".join(map(str, nodes)))
            log(ev="cardnode", nodes=nodes)
            return
        time.sleep(0.5)


threading.Thread(target=watch_node, daemon=True).start()
tenv = dict(env, TT_BIO_BC2_CARDPROC="1", TT_BIO_BC2_CARDPROC_ADDR=sock,
            TT_BIO_BC2_CARDPROC_NODE_FILE=str(node_file))
trajs = []
for i, (seed, cores) in enumerate(zip(seeds, traj_cores)):
    out = a.out / f"t{i}"
    out.mkdir(exist_ok=True)
    argv = ts(cores, [a.python, "perf/spd/bench.py", "--out", str(out), "--chip", str(a.chip), "--model", "bindcraft2",
                      "--bc2", str(a.bc2), "--seed", str(seed), "--warm", str(a.warm), "--inputs", a.inputs]
              + (["--share", str(a.share)] if a.share else []) + extra)
    trajs.append(subprocess.Popen(argv, env=tenv, cwd=REPO, start_new_session=True,
                                  stdout=open(out / "bench.out", "a"), stderr=subprocess.STDOUT))


def stop(*_):
    for p in trajs + [card]:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
rcs = [p.wait() for p in trajs]
wall = time.monotonic() - t0
try:
    card_rc = card.wait(timeout=120)
except subprocess.TimeoutExpired:
    os.killpg(card.pid, signal.SIGINT)
    card_rc = card.wait(timeout=60)
reps, cardsum = [], None
for i in range(a.n):
    for line in open(a.out / f"t{i}" / "bench.jsonl"):
        r = json.loads(line)
        if r.get("ev") == "rep":
            reps.append({k: r.get(k) for k in ("trajectory", "kind", "seed", "design_s", "iterations", "s_per_iter",
                                               "validate_s", "terminated", "aiclk", "loadavg", "other_load", "err")}
                        | {"proc": i})
with open(a.out / "card.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("ev") == "cardsum":
            cardsum = {k: r.get(k) for k in ("wall_s", "busy_s", "busy_frac", "requests", "by_call")}
iters = sum(r["iterations"] or 0 for r in reps)
warm = [r for r in reps if r["kind"] == "warm"]
log(ev="cardproc", n=a.n, wall_s=wall, rcs=rcs, card_rc=card_rc, iterations=iters,
    wall_per_iter=wall / iters if iters else None,
    warm_design_s=sum(r["design_s"] or 0 for r in warm), warm_iterations=sum(r["iterations"] or 0 for r in warm),
    card=cardsum, reps=reps, sha=sha, loadavg=os.getloadavg())
sys.exit(0 if not any(rcs) and card_rc == 0 else 1)
