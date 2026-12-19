"""Whole-box served RFD4 throughput on one Galaxy: the real controller + worker path, from this tree.

One arm = one controller and one `tt-bio worker` supervisor over `--chips`, a warm round (one job a chip,
discarded), then `--jobs` timed jobs a chip of `--count` designs each at the PopVax shape (336 tokens,
thinking_medium). While the timed jobs run it samples every chip's AICLK and the host load at 1 Hz and,
if `--pyspy N` is given, records N workers with py-spy (wall clock incl. idle, and GIL-only).

Writes `<out>/<arm>/arm.json`: per-job chip windows from the controller's own event log (start -> done
`created_at`), the design time the worker reports (`runtime_s`), the in-lease time outside the design, the
gap from a chip's `done` to its next `start`, and whole-box designs/s over the timed window.

    python3 perf/rfn_glx_host/served_box.py --out ~/rfn/rfn-glx-host/out --arm busy32 --chips 0-31
    python3 perf/rfn_glx_host/served_box.py --out ~/rfn/rfn-glx-host/out --arm quiet1 --chips 0
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
SPEC = TREE / "perf/dsfix/fixtures/rfd4_S336.yaml"


def tree_sha() -> str:
    """HEAD of this tree; a shipped `git archive` copy carries it in TREE_SHA instead."""
    f = TREE / "TREE_SHA"
    if f.exists():
        return f.read_text().strip()
    return subprocess.run(["git", "-C", str(TREE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def chips_of(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def cli(*args: str) -> list[str]:
    return [sys.executable, "-c", "import sys; from tt_bio.main import cli; sys.exit(cli())", *args]


def sample(stop: threading.Event, path: Path) -> None:
    """AICLK of every TT node on the box and the 1-minute load, once a second, until stopped. Every node, not
    the arm's chips: a Galaxy's sysfs node number is not always its chip id, and an idle Wormhole chip sits far
    below a busy one's clock, so the busy readings pick themselves out."""
    nodes = sorted(Path("/sys/class/tenstorrent").glob("tenstorrent!*"), key=lambda n: int(n.name.split("!")[1]))
    with path.open("w") as f:
        f.write("t\tload1\t" + "\t".join(f"n{n.name.split('!')[1]}" for n in nodes) + "\n")
        while not stop.wait(1.0):
            clk = []
            for n in nodes:
                try:
                    clk.append((n / "tt_aiclk").read_text().strip())
                except OSError:
                    clk.append("NA")
            f.write(f"{time.time():.1f}\t{os.getloadavg()[0]:.2f}\t" + "\t".join(clk) + "\n")
            f.flush()


def worker_pids(supervisor: int) -> list[int]:
    """The per-chip worker processes: the supervisor's spawned children, minus multiprocessing's tracker."""
    kids = subprocess.run(["pgrep", "-P", str(supervisor)], capture_output=True, text=True).stdout.split()
    return [int(k) for k in kids
            if "resource_tracker" not in Path(f"/proc/{k}/cmdline").read_text(errors="ignore")]


def timeline(db: Path, run_id: str) -> list[dict]:
    con = sqlite3.connect(db)
    rows = con.execute("SELECT worker_id, event_json, created_at FROM events WHERE run_id=? ORDER BY seq",
                       (run_id,)).fetchall()
    con.close()
    # A `start` names the shard's first design and a `done` names the example, so pair them by worker: a chip
    # worker runs one job at a time, and its `done` closes the job its last `start` opened.
    jobs: list[dict] = []
    open_: dict[str, dict] = {}
    for wid, ej, at in rows:
        ev = json.loads(ej)
        if ev.get("event") == "start":
            open_[wid] = {"worker": wid, "chip": ev.get("dev"), "start": at}
            jobs.append(open_[wid])
        elif ev.get("event") == "done" and wid in open_:
            r = ev.get("row") or {}
            open_.pop(wid).update(done=at, status=r.get("status"), runtime_s=r.get("runtime_s"),
                                  load_s=r.get("load_s"), n=len(r.get("names") or []))
    return sorted(jobs, key=lambda j: j["start"])


def summarise(jobs: list[dict]) -> dict:
    ok = [j for j in jobs if j.get("status") == "ok"]
    t0, t1 = min(j["start"] for j in ok), max(j["done"] for j in ok)
    designs = sum(j["n"] for j in ok)
    window = [j["done"] - j["start"] for j in ok]
    outside = [j["done"] - j["start"] - j["runtime_s"] for j in ok]
    gaps, by_worker = [], {}
    for j in ok:
        by_worker.setdefault(j["worker"], []).append(j)
    for js in by_worker.values():
        js.sort(key=lambda j: j["start"])
        gaps += [b["start"] - a["done"] for a, b in zip(js, js[1:])]
    med = statistics.median
    return {"jobs": len(ok), "designs": designs, "chips": len(by_worker), "span_s": round(t1 - t0, 2),
            "box_designs_per_s": round(designs / (t1 - t0), 5),
            "chip_s_per_design_median": round(med(window) / (designs / len(ok)), 3),
            "design_s_per_design_median": round(med(j["runtime_s"] for j in ok) / (designs / len(ok)), 3),
            "in_lease_outside_design_s_median": round(med(outside), 2),
            "gap_between_jobs_s_median": round(med(gaps), 2) if gaps else None,
            "gap_between_jobs_s_max": round(max(gaps), 2) if gaps else None}


def grade(out: Path, result: dict) -> None:
    """Fill `jobs`, `summary` and the clock/load readings of an arm from its controller DB and sampler log."""
    result["jobs"] = jobs = timeline(out / "ctl" / "controller.sqlite3", f"{result['arm']}-timed")
    result["summary"] = summarise(jobs)
    clk = [r.split("\t") for r in (out / "aiclk_load.tsv").read_text().splitlines()[1:]]
    busy = [int(v) for r in clk for v in r[2:] if v.isdigit() and int(v) > 600]
    result["aiclk_busy_median"] = statistics.median(busy) if busy else None
    result["aiclk_busy_min"] = min(busy) if busy else None
    result["load1_median"] = statistics.median(float(r[1]) for r in clk) if clk else None


def main() -> int:
    if sys.argv[1:2] == ["--regrade"]:  # re-grade finished arms in place: --regrade <out>/<arm> ...
        for d in map(Path, sys.argv[2:]):
            result = json.loads((d / "arm.json").read_text())
            grade(d, result)
            (d / "arm.json").write_text(json.dumps(result, indent=1) + "\n")
            print(d.name, json.dumps(result["summary"]), result["aiclk_busy_median"], result["load1_median"])
        return 0
    # An arm started in the background by a non-interactive shell inherits SIGINT ignored, and so would the workers
    # it spawns, so the stop below could not reach them. Take INT back and turn TERM into the same clean stop.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--chips", required=True, help="e.g. 0-31 or 0,5")
    ap.add_argument("--count", type=int, default=4, help="designs a job (the batch a chip runs)")
    ap.add_argument("--jobs", type=int, default=3, help="timed jobs a chip")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--pyspy", type=int, default=0, help="workers to record with py-spy during the timed run")
    ap.add_argument("--pyspy-s", type=int, default=90)
    ap.add_argument("--share", type=int, default=32,
                    help="host thread share a worker gets, as JapanFold's `chipworker serve --share 32`; the same in "
                         "both arms, so quiet vs busy measures contention and not a thread-cap change")
    a = ap.parse_args()
    chips = chips_of(a.chips)
    out = (a.out / a.arm).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    sys.path.insert(0, str(TREE))
    from tt_bio import runtime
    # Preset, so the supervisor's own cap (which only fills unset vars) leaves the served share in place.
    env = dict(os.environ, **runtime.host_thread_cap_env(a.share, None),
               PYTHONPATH=f"{TREE}:{os.environ.get('PYTHONPATH', '')}")
    logs = [open(out / "controller.log", "w"), open(out / "workers.log", "w")]
    procs = [subprocess.Popen(cli("controller", "--port", str(a.port), "--no-local-workers",
                                  "--state-dir", str(out / "ctl")), env=env, stdout=logs[0],
                              stderr=subprocess.STDOUT, start_new_session=True)]
    time.sleep(5)
    # --debug keeps the workers' own prints (the trunk's `[trace] ... captured` line names a traced arm as traced)
    procs.append(subprocess.Popen(cli("worker", "--connect", url, "--device_ids", ",".join(map(str, chips)), "--debug"),
                                  env=env, stdout=logs[1], stderr=subprocess.STDOUT, start_new_session=True))
    result: dict = {"arm": a.arm, "chips": chips, "count": a.count, "jobs_per_chip": a.jobs,
                    "tree": tree_sha(), "share": a.share,
                    "levers": os.environ.get("TT_BIO_LEVERS", ""), "host": os.uname().nodename,
                    "omp": env.get("OMP_NUM_THREADS"), "omp_wait": env.get("OMP_WAIT_POLICY")}
    try:
        from tt_bio.host_controller import connect_controller
        from tt_bio.rfd4.fleet import design_via_controller
        deadline = time.time() + 900
        while True:
            try:
                _, online = connect_controller(url)
            except Exception:  # noqa: BLE001 -- the controller is still starting
                online = 0
            if online >= len(chips) or time.time() > deadline:
                break
            time.sleep(5)
        result["online"] = online
        n = len(chips)
        t = time.time()
        design_via_controller(SPEC, out / "warm", controller_url=url, num_designs=a.count * n, shards=n,
                              seed=7, run_id=f"{a.arm}-warm", verbose=False)
        result["warm_s"] = round(time.time() - t, 1)
        stop = threading.Event()
        th = threading.Thread(target=sample, args=(stop, out / "aiclk_load.tsv"), daemon=True)
        th.start()
        spies = []

        def spy():
            time.sleep(30)  # into the steady state: host CPU by process and by thread, then py-spy
            for name, cmd in (("top.txt", "top -b -n 1 -w 220 | head -70"),
                              ("threads.txt", "ps -eLo pid,tid,pcpu,stat,comm --sort=-pcpu | head -150")):
                (out / name).write_text(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout)
            if a.pyspy:
                for i, pid in enumerate(worker_pids(procs[1].pid)[:a.pyspy]):
                    for tag, extra in (("wall", ["--idle"]), ("gil", ["--gil"])):
                        spies.append(subprocess.Popen(
                            [*os.environ.get("PYSPY", "py-spy").split(), "record", "-p", str(pid), "-d", str(a.pyspy_s),
                             "-r", "50", "--format", "raw", "-o", str(out / f"pyspy_{tag}_{i}.txt"), "--nonblocking",
                             *extra], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        threading.Thread(target=spy, daemon=True).start()
        run_id = f"{a.arm}-timed"
        design_via_controller(SPEC, out / "timed", controller_url=url, num_designs=a.count * n * a.jobs,
                              shards=n * a.jobs, seed=11, run_id=run_id, verbose=False)
        stop.set()
        for s in spies:
            s.wait(timeout=60)
        grade(out, result)
    finally:
        for p in reversed(procs):
            try:
                os.killpg(p.pid, signal.SIGINT)
                p.wait(timeout=120)
            except Exception:  # noqa: BLE001
                os.killpg(p.pid, signal.SIGKILL)
        (out / "arm.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result.get("summary"), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
