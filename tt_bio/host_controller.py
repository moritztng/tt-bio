"""The controller that fans one host's jobs out across that host's chips.

One worker process per chip leases jobs from it over HTTP on 127.0.0.1, so a run
of many targets or design shards uses every chip on the box. It is not a cluster
manager: it binds loopback only, and spreading work across machines is the job of
whatever runs on top (JapanFold, Slurm, a fifty-line loop). The HTTP interface a
platform drives and the protocol a worker speaks are the published contract,
docs/multi-host.md; ``examples/many_hosts.py`` drives four hosts with it.

Inputs travel to workers as bytes and outputs come back the same way unless a
worker proves it shares the submitter's filesystem, so the contract holds for a
worker in another container or mount namespace too."""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import math
import socket
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


#: How long a leased job stays with a worker that stops heartbeating. A worker renews
#: its leases every ``LEASE_S / HEARTBEAT_PER_LEASE`` seconds from a thread of its own,
#: whatever the fold is doing, so a live worker keeps a job of any length, and a dead
#: one's job goes back in the queue two minutes after it died instead of thirty. The
#: same policy as JapanFold's API-to-host lease, one level up (docs/multi-host.md).
LEASE_S = 120.0
#: Renewals per lease: ten seconds between heartbeats at the default lease.
HEARTBEAT_PER_LEASE = 12
#: Workers a job is handed to before a lapsed lease fails it. A worker that stops
#: heartbeating mid-job is usually a hang the input causes, and the next chip hangs the
#: same way: JapanFold's 584-residue Boltz-2 folds took ~10 chips each to its 25 min cap
#: on 10-19 before one was failed. Two leases still cover a single chip dying.
MAX_LEASES = 2
#: How recently an idle worker must have polled to be left a job it has the weights for. An
#: idle worker asks again at least every ``LONG_POLL_S``, so five seconds is a live one that
#: missed an ask.
IDLE_WARM_S = 5.0
#: The longest the controller holds a request that asked to wait (``wait_s`` on a lease,
#: ``wait`` on a run's events). Half of ``IDLE_WARM_S``, so a worker waiting for work is
#: always seen as live by the rule above.
LONG_POLL_S = IDLE_WARM_S / 2
#: The most events one answer of a run's events carries; the rest follow on the next ask.
EVENTS_PAGE = 500
#: A job whose lease spent longer than this before it started loaded its weights (``load_s``);
#: shorter is the between-jobs bookkeeping of a worker that already held them.
COLD_LOAD_S = 2.0
#: How long ``ControllerServer.shutdown`` lets requests in flight finish before it cuts their
#: connections, and how long it then waits for their threads.
DRAIN_S, CUT_S = 1.0, 5.0


class _Bell:
    """A counter requests sleep on: ``ring`` wakes every one that read an older count."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.count = 0
        self.closed = False

    def close(self) -> None:
        """Ring for good: nothing is held on a closed bell."""
        self.closed = True
        self.ring()

    def ring(self) -> None:
        with self._cond:
            self.count += 1
            self._cond.notify_all()

    def wait(self, heard: int, timeout: float) -> None:
        with self._cond:
            self._cond.wait_for(lambda: self.count != heard, timeout)


def diffusion_precision(cfg: dict[str, Any]) -> str | None:
    """The run's diffusion precision: the one asked for, else fp32 for a guided OpenDDE run,
    else None (the model's default). Guidance re-docks the movable chains whenever x0 clashes,
    and bf16's clashier x0 turned that into compressed chains about 9x as often as upstream
    (docs/constraint-guidance.md), so guided runs stay fp32 in every mode."""
    if cfg.get("diffusion_precision"):
        return cfg["diffusion_precision"]
    if cfg.get("use_tfg_guidance") and cfg.get("model") in ("opendde", "opendde-abag", "opendde-v2"):
        return "fp32"
    return None


# Boltz-2 packs per-run sampling, output, and steering dicts inside conf_kwargs and
# aff_kwargs even though Boltz2.__init__ only stores them on self for forward/predict.
# worker.py rebinds them per run so they must not force a weight reload.
_BOLTZ2_PER_RUN_KWARGS = ("predict_args", "steering_args")


def _strip_per_run_kwargs(val: Any) -> Any:
    if not isinstance(val, dict):
        return val
    return {k: v for k, v in val.items() if k not in _BOLTZ2_PER_RUN_KWARGS}


def run_config_hash(cfg: dict[str, Any]) -> str:
    """The part of a run's config that decides which weights a worker loads, hashed.

    A worker reloads exactly when this changes, and reports the one it holds as ``warm``, so
    the lease compares like with like. The model name alone was not that: Boltz-2's config
    carries no ``model`` key, so every Boltz-2 run was stored as model None and a worker with
    Boltz-2 resident never matched its own model's work, and ``--fast`` reloads under the
    same name."""
    keep = {k: cfg.get(k) for k in ("model", "fast", "method", "checkpoint")}
    keep["conf_kwargs"] = _strip_per_run_kwargs(cfg.get("conf_kwargs"))
    keep["aff_kwargs"] = _strip_per_run_kwargs(cfg.get("aff_kwargs"))
    # Only when set, so every config that does not choose a diffusion precision keeps the hash
    # it had before the option existed (a controller and its agents may run different versions).
    if prec := diffusion_precision(cfg):
        keep["diffusion_precision"] = prec
    # A design or dock run names its weights by engine and recipe, not by model. Without them
    # every design config hashed alike and a worker holding a design engine could not say so.
    keep.update({k: cfg[k] for k in ("kind", "engine", "recipe") if cfg.get(k)})
    # A cond spec decides which `cond.<channel>.*` projector weights come off the training
    # checkpoint and into the engine's registry (rfd4/network.apply_training_checkpoint), so
    # it belongs to "which weights a worker loads" as much as `checkpoint` does. Left out, two
    # runs that differ only in `conditioning` hashed alike, a warm worker skipped the reload
    # (worker.py only reads cfg["conditioning"] when it rebuilds the engine), and the second
    # run was served from the first one's registry: the cond spec was accepted, billed and
    # silently dropped. Only when set, like `diffusion_precision` above, so every config that
    # names no conditioning keeps the hash it had before.
    if cfg.get("conditioning"):
        keep["conditioning"] = cfg["conditioning"]
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _read_json(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length") or "0")
    if length <= 0:
        return {}
    raw = handler.rfile.read(length)
    return json.loads(raw.decode("utf-8"))


# Map the engine's fine-grained stage words (emitted by the worker and the
# model's progress callback) to the coarse pipeline phase a biologist follows.
_STAGE_MAP = {
    "loading": "prepare", "featuriz": "prepare", "prep": "prepare",
    "msa": "msa",
    "trunk": "fold", "pairformer": "fold", "diffusion": "fold", "sampling": "fold",
    "affinity": "score", "confidence": "score",
    "saving": "save", "writing": "save",
}


def _coarse_stage(event: dict[str, Any]) -> str | None:
    """The coarse phase an event implies, or None if it isn't a stage signal."""
    # A model reload is announced as a bare "loading" event, before the job's
    # "start". Read only as a stage word it set nothing, so a task waiting on a
    # reload showed no phase and JapanFold's stall watchdog took it for wedged.
    if event.get("event") in ("start", "loading"):
        return "prepare"
    s = str(event.get("stage") or "").lower()
    for key, phase in _STAGE_MAP.items():
        if key in s:
            return phase
    return None


class ControllerStore:
    """SQLite-backed controller state."""

    def __init__(self, path: Path, lease_s: float = LEASE_S, max_leases: int = MAX_LEASES):
        self.path = path
        self.lease_s = float(lease_s)
        self.max_leases = int(max_leases)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # What a held request sleeps on: a run was created, a run ended.
        self._work, self._ended = _Bell(), _Bell()
        self._rung: set[_Bell] = set()
        # Per run_config_hash, measured from completed jobs: seconds a warm worker spends on
        # one job, seconds a cold one spends loading before it starts, and when a warm worker
        # last took one (_load_pays). In memory: a restarted controller measures again and,
        # until it has, leases as it always did.
        self._costs: dict[str, dict[str, float]] = {}
        self._hash_of: dict[str, str] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL,
                    out_dir TEXT NOT NULL,
                    result_dir TEXT NOT NULL,
                    status TEXT NOT NULL,
                    owner TEXT,
                    model TEXT,
                    config_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    run_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    name TEXT NOT NULL DEFAULT '',
                    input_b64 TEXT NOT NULL DEFAULT '',
                    sidecar_b64 TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    stage TEXT,
                    worker_id TEXT,
                    lease_until REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    outputs_json TEXT,
                    error TEXT,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (run_id, job_id)
                );
                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    host TEXT NOT NULL,
                    accelerator TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    model TEXT,
                    warm TEXT,
                    last_seen REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    worker_id TEXT,
                    event_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                -- A store lives as long as its agent and keeps every job and event, so each lookup
                -- below scanned a table that grows all day. Every lease ran five such scans of jobs
                -- under self._lock (50 ms at 2.7k jobs on a JapanFold agent after 18 h), 32 workers
                -- polling saturated the lock, heartbeats and progress queued behind it, and served
                -- OpenDDE folds slowed from 162 s to 218 s until the agent restarted.
                CREATE INDEX IF NOT EXISTS jobs_worker_status ON jobs (worker_id, status);
                CREATE INDEX IF NOT EXISTS jobs_status_lease ON jobs (status, lease_until);
                CREATE INDEX IF NOT EXISTS events_run_seq ON events (run_id, seq);
                """
            )
            # Migrate pre-existing tables that lack newer columns.
            for stmt in ("ALTER TABLE jobs ADD COLUMN stage TEXT",
                         "ALTER TABLE runs ADD COLUMN owner TEXT",
                         "ALTER TABLE runs ADD COLUMN model TEXT",
                         "ALTER TABLE workers ADD COLUMN model TEXT",
                         "ALTER TABLE workers ADD COLUMN warm TEXT",
                         "ALTER TABLE jobs ADD COLUMN sidecar_b64 TEXT NOT NULL DEFAULT ''"):
                try:
                    conn.execute(stmt)
                except sqlite3.OperationalError:
                    pass  # column already present

    @contextmanager
    def _write(self):
        """One write transaction under the lock. A bell added to ``_rung`` inside it sounds
        after the commit, so the request it wakes finds the change."""
        with self._lock:
            with self._connect() as conn:
                yield conn
            rung, self._rung = self._rung, set()
        for bell in rung:
            bell.ring()

    @staticmethod
    def _hold(bell: _Bell, wait: float, ask, done):
        """``ask()`` until ``done(answer)`` or ``wait`` seconds pass, sleeping on ``bell``
        between asks. Returns the last answer; ``wait`` 0 asks once."""
        deadline = time.monotonic() + min(max(wait, 0.0), LONG_POLL_S)
        while True:
            heard = bell.count
            answer = ask()
            left = deadline - time.monotonic()
            if done(answer) or left <= 0 or bell.closed:
                return answer
            bell.wait(heard, left)

    def close(self) -> None:
        """Answer every held request now, and hold no more."""
        self._work.close()
        self._ended.close()

    def create_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_id = payload.get("run_id") or uuid.uuid4().hex[:12]
        now = time.time()
        jobs = payload["jobs"]
        config = payload["config"]
        with self._write() as conn:
            # A run created again under its id (JapanFold's retry of a job on the same host) starts
            # over: the earlier attempt's job rows and events would otherwise answer for it.
            conn.execute("DELETE FROM jobs WHERE run_id = ?", (run_id,))
            conn.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
            conn.execute(
                """
                INSERT OR REPLACE INTO runs
                    (run_id, data, out_dir, result_dir, status, owner, model, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    payload["data"],
                    payload["out_dir"],
                    payload["result_dir"],
                    "running",
                    payload.get("owner"),  # opaque fairness key (hash of the user's session, never the secret)
                    config.get("model"),   # which model these jobs need — drives worker model-affinity
                    json.dumps(config),
                    now,
                    now,
                ),
            )
            for job in jobs:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO jobs
                        (run_id, job_id, name, input_b64, sidecar_b64, status, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        run_id,
                        job["id"],
                        job.get("name", ""),
                        job.get("input_b64", ""),
                        job.get("sidecar_b64", ""),
                        now,
                    ),
                )
            self.add_event(conn, run_id, None, {"event": "run", "run_id": run_id, "total": len(jobs)})
            self._rung.add(self._work)
        return {"run_id": run_id, "total": len(jobs)}

    def add_event(self, conn: sqlite3.Connection, run_id: str, worker_id: str | None, event: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO events (run_id, worker_id, event_json, created_at) VALUES (?, ?, ?, ?)",
            (run_id, worker_id, json.dumps(event), time.time()),
        )

    def lease(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Hand a worker its next jobs, all from one run.

        With ``wait_s`` an empty answer is held until a run is created or that long has
        passed (``LONG_POLL_S`` at most), so an idle worker starts a job when it arrives
        instead of at its next poll."""
        return self._hold(self._work, float(payload.get("wait_s") or 0),
                          lambda: self._lease(payload), lambda answer: answer["jobs"])

    def _lease(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One pass of ``lease``.

        A worker that asks for work is holding none, so any job still leased to it is
        one it abandoned (a respawned process under the same id, a completion that
        never arrived) and goes back in the queue now. Otherwise its heartbeats would
        keep renewing a lease on work nobody is doing. The one exception is a job the
        worker names in ``finishing``: its fold is done and the worker is writing its
        outputs on the host while the chip starts the next job, so it stays leased."""
        worker = payload["worker"]
        worker_id = worker["worker_id"]
        warm = worker.get("warm")  # run_config_hash of the weights this worker has resident
        batch_size = max(1, int(payload.get("batch_size") or 1))
        now = time.time()
        lease_until = now + self.lease_s
        with self._write() as conn:
            self._upsert_worker(conn, worker, now)
            finishing = [str(j) for j in payload.get("finishing") or []]
            conn.execute("UPDATE jobs SET lease_until=0 WHERE worker_id=? AND status='running' "
                         f"AND job_id NOT IN ({','.join('?' * len(finishing))})",
                         (worker_id, *finishing))
            self._fail_spent_leases(conn, now)
            # Work-conserving max-min fair share across users (owners). Devices in
            # use right now, per owner:
            load: dict[str, int] = {}
            for r in conn.execute(
                "SELECT r.owner AS owner, COUNT(*) AS n "
                "FROM jobs j JOIN runs r ON r.run_id = j.run_id "
                "WHERE j.status='running' AND j.lease_until >= ? GROUP BY r.owner",
                (now,),
            ):
                load[r["owner"]] = r["n"]
            # Every job that could be handed out now (queued, or a lease that
            # expired), oldest first.
            rows = conn.execute(
                """
                SELECT j.run_id, j.job_id, j.name, j.input_b64, j.sidecar_b64, j.updated_at, r.owner, r.model, r.config_json
                FROM jobs j
                JOIN runs r ON r.run_id = j.run_id
                WHERE r.status = 'running'
                  AND (j.status = 'pending' OR (j.status = 'running' AND j.lease_until < ?))
                ORDER BY j.updated_at, j.job_id
                """,
                (now,),
            ).fetchall()
            hashes: dict[str, str] = {}

            def cold(row):
                if row["run_id"] not in hashes:
                    hashes[row["run_id"]] = run_config_hash(json.loads(row["config_json"]))
                return hashes[row["run_id"]] != warm

            # Leave a job to an idle worker that already holds its weights. Ranking jobs for
            # the asking worker alone never did that: on a quiet fleet the first of 31 idle
            # chips to poll took every job, whatever it had loaded, and production reloaded
            # esmfold2-fast on 31 of 35 folds, 125 s of load for an 11 s fold. The warm
            # worker is woken by the same new run, and one that is busy or silent is not counted,
            # so no job waits on a chip that cannot take it now.
            idle_warm = {r["warm"] for r in conn.execute(
                "SELECT w.warm FROM workers w WHERE w.warm IS NOT NULL AND w.worker_id != ? "
                "AND w.last_seen >= ? AND NOT EXISTS (SELECT 1 FROM jobs j WHERE "
                "j.worker_id = w.worker_id AND j.status = 'running' AND j.lease_until >= ?)",
                (worker_id, now - IDLE_WARM_S, now))}
            rows = [r for r in rows if not (cold(r) and hashes[r["run_id"]] in idle_warm)]
            # A lookahead lease (a worker asking for its NEXT job while its chip folds this one)
            # names the run whose model it holds: a job of another run could not be prepared
            # with that model's config, and would wait on a reload behind this fold for nothing.
            # Nor does it take a job an idle chip holding the same weights could start NOW: the
            # filter above only spares those from COLD askers, and a lookahead asker is warm.
            if payload.get("run_id"):
                rows = [r for r in rows if r["run_id"] == payload["run_id"]
                        and not cold(r) and hashes[r["run_id"]] not in idle_warm]
            # And leave it to the busy ones when they clear it sooner than a load (_load_pays).
            if any(cold(r) for r in rows):
                busy = dict(conn.execute(
                    "SELECT w.warm, COUNT(*) FROM workers w WHERE w.warm IS NOT NULL AND w.worker_id != ? "
                    "AND EXISTS (SELECT 1 FROM jobs j WHERE j.worker_id = w.worker_id AND "
                    "j.status = 'running' AND j.lease_until >= ?) GROUP BY w.warm",
                    (worker_id, now)).fetchall())
                pending = collections.Counter(hashes[r["run_id"]] for r in rows if cold(r))
                pays = {h: self._load_pays(h, n, busy.get(h, 0), now) for h, n in pending.items()}
                rows = [r for r in rows if not cold(r) or pays[hashes[r["run_id"]]]]
            if not rows:
                return {"jobs": [], "lease_s": self.lease_s}
            # When this worker would have to evict its resident weights, leave the load
            # to an empty idle worker first, or to an idle worker whose hash more active
            # workers on this box hold (strictly greater count so equal-count singletons
            # never wait on each other). A worker with warm work in ``rows`` never yields.
            if warm is not None and not any(not cold(r) for r in rows):
                idle_others = [r["warm"] for r in conn.execute(
                    "SELECT w.warm FROM workers w WHERE w.worker_id != ? "
                    "AND w.last_seen >= ? AND NOT EXISTS (SELECT 1 FROM jobs j WHERE "
                    "j.worker_id = w.worker_id AND j.status = 'running' AND j.lease_until >= ?)",
                    (worker_id, now - IDLE_WARM_S, now))]
                if idle_others:
                    if any(h is None for h in idle_others):
                        return {"jobs": [], "lease_s": self.lease_s}
                    # Count each active worker under the hash of its running job (if any),
                    # else its resident warm hash, so a worker already switching away from a
                    # model does not inflate that model's count during a burst.
                    busy_hash: dict[str, str] = {}
                    for rw in conn.execute(
                        "SELECT j.worker_id, j.run_id, r.config_json FROM jobs j "
                        "JOIN runs r ON r.run_id = j.run_id "
                        "WHERE j.status = 'running' AND j.lease_until >= ?", (now,)):
                        rid = rw["run_id"]
                        if rid not in hashes:
                            hashes[rid] = run_config_hash(json.loads(rw["config_json"]))
                        busy_hash[rw["worker_id"]] = hashes[rid]
                    counts: collections.Counter[str] = collections.Counter()
                    for rw in conn.execute(
                        "SELECT w.worker_id, w.warm FROM workers w "
                        "WHERE w.last_seen >= ? OR EXISTS (SELECT 1 FROM jobs j WHERE "
                        "j.worker_id = w.worker_id AND j.status = 'running' AND j.lease_until >= ?)",
                        (now - IDLE_WARM_S, now)):
                        h = busy_hash.get(rw["worker_id"], rw["warm"])
                        if h is not None:
                            counts[h] += 1
                    mine = counts[warm]
                    if any(counts[h] > mine for h in idle_others):
                        return {"jobs": [], "lease_s": self.lease_s}
            # Pick by, in order: (1) fairness — the owner using the fewest devices
            # right now; (2) model affinity — among equally-underserved owners,
            # prefer a job whose model this worker already has loaded, so it
            # doesn't reload; (3) oldest. So one user alone fills the cluster, many
            # users get a fair share, and each device tends to stay on one model
            # (reloading only when its model has no waiting work). A device idles
            # while a job waits only for the second an idle warm one takes to poll.
            # (4) Within one submission, the largest input first. A run's jobs share one
            # updated_at, so job_id (the file name) used to decide, and the biggest protein of a
            # batch could start last and run alone while every other chip idled: 32 proteins of
            # 98-585 aa on 8 cards ended on the 585-aa fold. Longest-first is the classic bound
            # for that tail. The input's size stands in for its cost (residues dominate a
            # YAML/FASTA); a retried job's newer updated_at still puts it behind.
            def rank(row):
                return (load.get(row["owner"], 0), cold(row), row["updated_at"],
                        -len(row["input_b64"]), row["job_id"])
            chosen = min(rows, key=rank)
            run_id = chosen["run_id"]
            if not cold(chosen):
                self._costs.setdefault(hashes[run_id], {})["warm_at"] = now
            config_json = chosen["config_json"]
            run_rows = sorted((row for row in rows if row["run_id"] == run_id), key=rank)
            take = batch_size
            if take > 1 and not payload.get("run_id"):
                # Split queued bursts fairly across idle workers eligible for this run so a small
                # burst fans out instead of landing on the first worker to poll.
                chosen_hash = hashes[run_id]
                other_idle = [r["warm"] for r in conn.execute(
                    "SELECT w.warm FROM workers w WHERE w.worker_id != ? "
                    "AND w.last_seen >= ? AND NOT EXISTS (SELECT 1 FROM jobs j WHERE "
                    "j.worker_id = w.worker_id AND j.status = 'running' AND j.lease_until >= ?)",
                    (worker_id, now - IDLE_WARM_S, now))]
                eligible = sum(1 for h in other_idle if h == chosen_hash)
                if not eligible and cold(chosen):
                    eligible = sum(1 for h in other_idle if h is None)
                total_avail = 1 + eligible
                take = min(take, max(1, (len(run_rows) + total_avail - 1) // total_avail))
            picked = run_rows[:take]
            jobs = []
            for row in picked:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status='running', worker_id=?, lease_until=?, attempts=attempts+1, updated_at=?
                    WHERE run_id=? AND job_id=?
                    """,
                    (worker_id, lease_until, now, row["run_id"], row["job_id"]),
                )
                jobs.append({
                    "id": row["job_id"],
                    "name": row["name"],
                    "input_b64": row["input_b64"],
                    **({"sidecar_b64": row["sidecar_b64"]} if row["sidecar_b64"] else {}),
                })
            return {"run_id": run_id, "config": json.loads(config_json), "jobs": jobs,
                    "lease_s": self.lease_s}

    def _upsert_worker(self, conn: sqlite3.Connection, worker: dict[str, Any], now: float) -> None:
        """Register/refresh a worker's heartbeat (last_seen) and resident model."""
        conn.execute(
            """
            INSERT INTO workers (worker_id, host, accelerator, device_id, label, model, warm, last_seen)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(worker_id) DO UPDATE SET
                host=excluded.host, accelerator=excluded.accelerator,
                device_id=excluded.device_id, label=excluded.label,
                model=excluded.model, warm=excluded.warm, last_seen=excluded.last_seen
            """,
            (worker["worker_id"], worker["host"], worker["accelerator"],
             str(worker["device_id"]), worker["label"], worker.get("model"),
             worker.get("warm"), now),
        )

    def heartbeat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """A liveness ping a worker sends while it's busy computing (and so not
        leasing), so the fleet never shows an active worker as offline.

        It also renews the leases of the jobs this worker holds. Without that a job
        longer than the lease was handed to a second worker while the first was
        still computing it, and ``complete_job`` then discarded the first result
        because the lease had moved: a 1792-residue Protenix-v2 fold (45 min) never
        finished, it restarted on a new chip every 30 min. A worker that dies stops
        heartbeating, so its jobs still go back to the queue ``lease_s`` later.

        The answer carries ``lease_s`` so the worker paces its heartbeat to this
        controller's lease rather than to a constant of its own."""
        now = time.time()
        worker = payload["worker"]
        with self._write() as conn:
            self._upsert_worker(conn, worker, now)
            conn.execute(
                "UPDATE jobs SET lease_until=? WHERE worker_id=? AND status='running'",
                (now + self.lease_s, worker["worker_id"]))
        return {"ok": True, "lease_s": self.lease_s}

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        """Cancel a run: stop new jobs being leased (run no longer 'running')
        and mark its unfinished jobs canceled. A job already on a chip runs to its
        end, and ``complete_job`` then drops its result."""
        now = time.time()
        with self._write() as conn:
            conn.execute("UPDATE runs SET status='canceled', updated_at=? WHERE run_id=?", (now, run_id))
            conn.execute(
                "UPDATE jobs SET status='canceled', lease_until=NULL, updated_at=? "
                "WHERE run_id=? AND status IN ('pending','running')", (now, run_id))
            self.add_event(conn, run_id, None, {"event": "run_done", "status": "canceled", "failed": 0})
            self._rung.add(self._ended)
        return {"ok": True}

    def run_status(self, run_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return {"status": row["status"] if row else "missing"}

    def run_jobs(self, run_id: str) -> list[dict[str, Any]]:
        """Per-input snapshot for a run: each job's id, status and live phase.
        One cheap query regardless of event volume, so it scales to many inputs."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT job_id, status, stage FROM jobs WHERE run_id=? ORDER BY rowid",
                (run_id,),
            ).fetchall()
        return [{"id": r["job_id"], "status": r["status"], "stage": r["stage"]} for r in rows]

    def record_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_id = payload["run_id"]
        worker_id = payload.get("worker_id")
        event = payload["event"]
        with self._write() as conn:
            self.add_event(conn, run_id, worker_id, event)
            if worker_id:
                now = time.time()
                # An event is also a sign of life — keep the heartbeat fresh.
                conn.execute("UPDATE workers SET last_seen=? WHERE worker_id=?", (now, worker_id))
                # Attribute the stage to this worker's currently-running job, so
                # each input's live phase is queryable. One job per worker at a
                # time (batch_size=1), so worker_id + running pins it exactly.
                phase = _coarse_stage(event)
                if phase:
                    conn.execute(
                        "UPDATE jobs SET stage=?, updated_at=? "
                        "WHERE run_id=? AND worker_id=? AND status='running'",
                        (phase, now, run_id, worker_id))
        return {"ok": True}

    def complete_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_id = payload["run_id"]
        worker_id = payload["worker_id"]
        row = payload["result"]
        outputs = payload.get("outputs") or None
        status = row.get("status", "failed")
        now = time.time()
        with self._write() as conn:
            # Scope the completion to the worker that still holds the lease. If this
            # worker's lease had expired and the job was re-dispatched to another
            # worker, a late completion matches nothing and is ignored — so it can't
            # overwrite the new worker's result, nor flip a job the run already
            # canceled back to ok/failed.
            changed = conn.execute(
                """
                UPDATE jobs
                SET status=?, result_json=?, outputs_json=?, error=?, lease_until=NULL, updated_at=?
                WHERE run_id=? AND job_id=? AND worker_id=? AND status='running'
                """,
                (
                    status,
                    json.dumps(row),
                    json.dumps(outputs) if outputs else None,
                    row.get("error"),
                    now,
                    run_id,
                    row["id"],
                    worker_id,
                ),
            ).rowcount
            if not changed:
                return {"ok": True}
            self._note_cost(conn, run_id, row)
            event = payload.get("event")
            if event:
                self.add_event(conn, run_id, worker_id, event)
            self._finish_run(conn, run_id, now)
        return {"ok": True}

    def _run_hash(self, conn: sqlite3.Connection, run_id: str) -> str | None:
        if run_id not in self._hash_of:
            got = conn.execute("SELECT config_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if got is None:
                return None
            if len(self._hash_of) > 4096:
                self._hash_of.clear()
            self._hash_of[run_id] = run_config_hash(json.loads(got["config_json"]))
        return self._hash_of[run_id]

    def _note_cost(self, conn: sqlite3.Connection, run_id: str, row: dict[str, Any]) -> None:
        """Fold a finished job's ``load_s`` and ``runtime_s`` into its hash's costs: a job that
        loaded gives the load time, one that did not gives a warm job's time on its chip."""
        try:
            load, run = float(row.get("load_s")), float(row.get("runtime_s"))
        except (TypeError, ValueError):
            return
        h = self._run_hash(conn, run_id)
        if h is None or row.get("status") != "ok":
            return
        cost = self._costs.setdefault(h, {})
        key, value = ("load_s", load) if load > COLD_LOAD_S else ("job_s", load + run)
        cost[key] = value if key not in cost else 0.7 * cost[key] + 0.3 * value

    def _load_pays(self, h: str, pending: int, busy: int, now: float) -> bool:
        """Whether a cold worker should load ``h``'s weights for one of its ``pending`` jobs
        while ``busy`` workers that hold them run other jobs. The API's rule across tasks
        (japanfold jobqueue._wait_for_warm), applied inside a run: load when those workers
        would take longer than one load to clear the jobs (pending x job time > busy x load
        time), or when none of them has started one for a load's time (stuck in long jobs,
        or not taking these). Without that, a run of short jobs spread over every chip that
        polled: on 2026-12-19 a 20-shard ESMC embed on a JapanFold Galaxy ran 5 shards on its
        5 warm chips in 1.6 s while 15 cold chips each loaded for 7-12 s to run the other 15.
        Before both costs are measured, a load always pays."""
        cost = self._costs.get(h) or {}
        if not busy or "job_s" not in cost or "load_s" not in cost:
            return True
        load = cost["load_s"]
        return (now - cost.get("warm_at", -math.inf) >= load
                or pending * cost["job_s"] > busy * load)

    def _fail_spent_leases(self, conn: sqlite3.Connection, now: float) -> None:
        """Fail each job whose lease lapsed on its last allowed worker, instead of handing
        a hang to one chip after another (``MAX_LEASES``)."""
        for row in conn.execute(
            "SELECT run_id, job_id FROM jobs WHERE status='running' AND lease_until < ? AND attempts >= ?",
            (now, self.max_leases),
        ).fetchall():
            error = (f"no result after {self.max_leases} workers: each stopped heartbeating "
                     f"(hung or died) while running this input")
            conn.execute(
                "UPDATE jobs SET status='failed', result_json=?, error=?, lease_until=NULL, updated_at=? "
                "WHERE run_id=? AND job_id=?",
                (json.dumps({"id": row["job_id"], "status": "failed", "error": error}), error, now,
                 row["run_id"], row["job_id"]),
            )
            self._finish_run(conn, row["run_id"], now)

    def _finish_run(self, conn: sqlite3.Connection, run_id: str, now: float) -> None:
        pending = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE run_id=? AND status IN ('pending', 'running')",
            (run_id,),
        ).fetchone()["n"]
        if pending:
            return
        failed = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE run_id=? AND status != 'ok'",
            (run_id,),
        ).fetchone()["n"]
        run_status = "failed" if failed else "ok"
        # Only conclude a run that's still running — never overwrite a
        # 'canceled' status set by cancel_run with a late job completion.
        changed = conn.execute(
            "UPDATE runs SET status=?, updated_at=? WHERE run_id=? AND status='running'",
            (run_status, now, run_id),
        ).rowcount
        if changed:
            self.add_event(conn, run_id, None, {"event": "run_done", "status": run_status, "failed": failed})
            self._rung.add(self._ended)

    def results(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [
                json.loads(row["result_json"])
                for row in conn.execute(
                    "SELECT result_json FROM jobs WHERE run_id=? AND result_json IS NOT NULL ORDER BY updated_at",
                    (run_id,),
                )
            ]

    def job_outputs(self, run_id: str, job_id: str) -> dict[str, str]:
        """Return the output files this job produced as {name: base64_bytes}."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT outputs_json FROM jobs WHERE run_id=? AND job_id=?",
                (run_id, job_id),
            ).fetchone()
        if not row or not row["outputs_json"]:
            return {}
        try:
            return json.loads(row["outputs_json"]) or {}
        except Exception:
            return {}

    def cluster(self, stale_after: float = 20.0) -> dict[str, Any]:
        """What this host advertises: its workers, how many can compute now, and
        run/job counts. Used for operator + platform status.

        A worker registers only once its chip has opened, so ``online_workers`` is
        the number of usable chips, not the number installed: a chip that fails to
        open never appears. Each worker also names the model it has resident and
        the jobs it holds. It heartbeats on every lease poll (~1 s when idle) and
        from its own thread while busy, so one not seen within ``stale_after``
        seconds is treated as gone.
        """
        now = time.time()
        with self._connect() as conn:
            workers = [dict(row) for row in conn.execute(
                "SELECT worker_id, host, accelerator, device_id, label, model, last_seen "
                "FROM workers ORDER BY host, device_id"
            )]
            held: dict[str, list[dict[str, str]]] = {}
            for row in conn.execute(
                "SELECT worker_id, run_id, job_id FROM jobs "
                "WHERE status='running' AND lease_until >= ?", (now,)):
                held.setdefault(row["worker_id"], []).append(
                    {"run_id": row["run_id"], "job_id": row["job_id"]})
            run_rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM runs GROUP BY status"
            ).fetchall()
            job_rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"
            ).fetchall()
        for w in workers:
            w["idle_s"] = round(now - float(w["last_seen"]), 1)
            w["online"] = w["idle_s"] <= stale_after
            w["running"] = held.get(w["worker_id"], [])
        hosts: dict[str, dict[str, Any]] = {}
        for w in workers:
            if not w["online"]:
                continue
            h = hosts.setdefault(w["host"], {"host": w["host"], "devices": 0, "accelerators": set()})
            h["devices"] += 1
            h["accelerators"].add(w["accelerator"])
        host_list = sorted(
            ({"host": h["host"], "devices": h["devices"], "accelerators": sorted(h["accelerators"])}
             for h in hosts.values()),
            key=lambda h: h["host"],
        )
        return {
            "now": now,
            "workers": workers,
            "online_workers": sum(1 for w in workers if w["online"]),
            "total_workers": len(workers),
            "hosts": host_list,
            "runs": {row["status"]: row["n"] for row in run_rows},
            "jobs": {row["status"]: row["n"] for row in job_rows},
        }

    def events(self, run_id: str, after: int, wait: float = 0.0) -> dict[str, Any]:
        """A run's events after ``after``. With ``wait`` the answer is held that long
        (``LONG_POLL_S`` at most) or until the run ends, so a reader that polls with it
        learns of the end at once and of progress at its usual pace."""
        return self._hold(self._ended, wait, lambda: self._events(run_id, after),
                          lambda answer: answer["status"] != "running"
                          or len(answer["events"]) == EVENTS_PAGE)

    def _events(self, run_id: str, after: int) -> dict[str, Any]:
        with self._connect() as conn:
            # One snapshot for all the reads: in autocommit a job could end between them, and the
            # reader would get a final status without that job's `done` event.
            conn.execute("BEGIN")
            events = [
                {"seq": row["seq"], **json.loads(row["event_json"])}
                for row in conn.execute(
                    "SELECT seq, event_json FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?",
                    (run_id, after, EVENTS_PAGE + 1),
                )
            ]
            run = conn.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()
            totals = conn.execute(
                """
                SELECT
                  COUNT(*) AS total,
                  SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) AS ok,
                  SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS failed
                FROM jobs WHERE run_id=?
                """,
                (run_id,),
            ).fetchone()
        status = run["status"] if run else "missing"
        if len(events) > EVENTS_PAGE:
            status = "running"  # a reader stops at a final status, so not before the last page
        return {
            "events": events[:EVENTS_PAGE],
            "status": status,
            "total": totals["total"] or 0,
            "ok": totals["ok"] or 0,
            "failed": totals["failed"] or 0,
        }


class HTTPServer(ThreadingHTTPServer):
    """A ``ThreadingHTTPServer`` that knows its request threads and is quiet about a client
    that left.

    The stdlib keeps no list of daemon request threads, so nothing could wait for them, and one
    still writing to stderr when the interpreter finalises aborts the process (SIGABRT after a
    successful run)."""

    def __init__(self, *args, **kwargs):
        self._requests: dict[threading.Thread, socket.socket] = {}
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        thread = threading.Thread(target=self.process_request_thread,
                                  args=(request, client_address), daemon=True)
        self._requests[thread] = request
        try:
            thread.start()
        except BaseException:
            del self._requests[thread]
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._requests.pop(threading.current_thread(), None)

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    def drain(self) -> None:
        """Wait for the request threads, cutting the connections of those still busy after
        ``DRAIN_S``. Call it once nothing is accepted any more."""
        requests = list(self._requests.items())
        deadline = time.monotonic() + DRAIN_S
        for thread, _ in requests:
            thread.join(max(0.0, deadline - time.monotonic()))
        for thread, request in requests:
            if thread.is_alive():
                try:
                    request.shutdown(socket.SHUT_RDWR)  # e.g. an idle client that sent nothing
                except OSError:
                    pass  # closed since
        deadline = time.monotonic() + CUT_S
        for thread, _ in requests:
            thread.join(max(0.0, deadline - time.monotonic()))


class ControllerServer:
    """The HTTP face of :class:`ControllerStore`, on loopback only."""

    def __init__(self, port: int, db_path: Path, lease_s: float = LEASE_S, max_leases: int = MAX_LEASES):
        self.store = ControllerStore(db_path, lease_s, max_leases)
        store = self.store

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: ANN001
                return

            def do_POST(self):  # noqa: N802
                try:
                    payload = _read_json(self)
                    if self.path == "/runs":
                        _json_response(self, 200, store.create_run(payload))
                    elif self.path == "/lease":
                        _json_response(self, 200, store.lease(payload))
                    elif self.path == "/events":
                        _json_response(self, 200, store.record_event(payload))
                    elif self.path == "/complete":
                        _json_response(self, 200, store.complete_job(payload))
                    elif self.path == "/heartbeat":
                        _json_response(self, 200, store.heartbeat(payload))
                    elif self.path.startswith("/runs/") and self.path.endswith("/cancel"):
                        _json_response(self, 200, store.cancel_run(self.path.split("/")[2]))
                    else:
                        _json_response(self, 404, {"error": "not found"})
                except Exception as exc:
                    _json_response(self, 500, {"error": str(exc)})

            def do_GET(self):  # noqa: N802
                # A store error (e.g. sqlite CANTOPEN on a full disk) must not
                # kill the handler thread: the client's poll would die with
                # RemoteDisconnected and take the whole run down with it.
                # Answer 503 instead — transient, retriable, run survives.
                try:
                    parsed = urllib.parse.urlparse(self.path)
                    if parsed.path == "/cluster":
                        _json_response(self, 200, store.cluster())
                    elif parsed.path == "/healthz":
                        _json_response(self, 200, {"ok": True})
                    elif parsed.path.startswith("/runs/") and parsed.path.endswith("/events"):
                        run_id = parsed.path.split("/")[2]
                        query = urllib.parse.parse_qs(parsed.query)
                        after = int((query.get("after") or ["0"])[0])
                        wait = float((query.get("wait") or ["0"])[0])
                        _json_response(self, 200, store.events(run_id, after, wait))
                    elif parsed.path.startswith("/runs/") and parsed.path.endswith("/results"):
                        run_id = parsed.path.split("/")[2]
                        _json_response(self, 200, {"results": store.results(run_id)})
                    elif parsed.path.startswith("/runs/") and parsed.path.endswith("/status"):
                        _json_response(self, 200, store.run_status(parsed.path.split("/")[2]))
                    elif parsed.path.startswith("/runs/") and parsed.path.endswith("/jobs"):
                        _json_response(self, 200, {"jobs": store.run_jobs(parsed.path.split("/")[2])})
                    elif "/jobs/" in parsed.path and parsed.path.endswith("/outputs"):
                        parts = parsed.path.split("/")
                        # /runs/<run_id>/jobs/<job_id>/outputs
                        if len(parts) == 6 and parts[1] == "runs" and parts[3] == "jobs":
                            _json_response(self, 200, {"outputs": store.job_outputs(parts[2], parts[4])})
                        else:
                            _json_response(self, 404, {"error": "not found"})
                    else:
                        _json_response(self, 404, {"error": "not found"})
                except Exception as exc:
                    _json_response(self, 503, {"error": str(exc)})

        self.httpd = HTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]

    def serve_in_background(self) -> threading.Thread:
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        return thread

    def shutdown(self) -> None:
        """Stop accepting and wait for the requests in flight, so no thread of this server is
        left to run into the interpreter's exit."""
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()
        self.httpd.drain()


class ControllerUnreachable(RuntimeError):
    """The controller is down, or it is up with no worker able to compute.

    Its own class so the CLI can print it as an error instead of a traceback
    (``main._Cli.invoke``), the way ``DeviceInUseError`` already works. Nothing ran, so
    there is no result to report and no point continuing.
    """


class ControllerClient:
    def __init__(self, base_url: str, timeout: float = 120.0, read_attempts: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.read_attempts = self.READ_ATTEMPTS if read_attempts is None else read_attempts

    #: Attempts for a transient failure of an idempotent read, and the backoff between them.
    #: A co-tenant filling the shared disk makes the store raise, the handler answers 503
    #: (``do_GET`` below), and an unretried poll kills the run: that burst killed 58 folds on
    #: 2026-08-03. `predict` grew its own 5x backoff around ``events`` in response; the three
    #: fleet design paths (boltzgen, rfd3, pxdesign) never did, so they still died on it. The
    #: retry belongs here, on the one call every reader goes through, not at each loop.
    READ_ATTEMPTS = 5

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        # Every GET here is a read, so replaying one is free, and so is /complete: a
        # result settles once, from the lease holder, and a replay of one that landed
        # matches nothing (``complete_job``). Unretried, one dropped /complete left the
        # job running under a worker that heartbeats on, so the run never ended. A
        # replayed /lease would double-serve a job and a replayed /events duplicates a
        # line, so neither is retried. And only on a transient signal: a 4xx is the
        # controller's settled answer, so retrying a missing run would just spend the
        # backoff before giving the same reply.
        attempts = self.read_attempts if method == "GET" or path == "/complete" else 1
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code < 500 or attempt == attempts - 1:
                    raise RuntimeError(f"controller error {exc.code}: {body}") from exc
            except urllib.error.URLError:
                if attempt == attempts - 1:
                    raise
            time.sleep(2 ** attempt)
        raise AssertionError("unreachable")  # the loop either returns or raises

    def create_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/runs", payload)

    def lease(self, worker: dict[str, Any], batch_size: int, wait: float = 0.0,
              finishing=(), run_id: str | None = None) -> dict[str, Any]:
        """Lease work. With ``wait`` the controller holds an empty answer that long, or
        until a run is created. ``run_id`` takes only that run's jobs."""
        payload = {"worker": worker, "batch_size": batch_size, **({"wait_s": wait} if wait else {})}
        if finishing:
            payload["finishing"] = list(finishing)
        if run_id:
            payload["run_id"] = run_id
        return self._request("POST", "/lease", payload)

    def event(self, run_id: str, worker_id: str, event: dict[str, Any]) -> None:
        self._request("POST", "/events", {"run_id": run_id, "worker_id": worker_id, "event": event})

    def complete(
        self,
        run_id: str,
        worker_id: str,
        row: dict[str, Any],
        event: dict[str, Any],
        outputs: dict[str, str] | None = None,
    ) -> None:
        payload = {"run_id": run_id, "worker_id": worker_id, "result": row, "event": event}
        if outputs:
            payload["outputs"] = outputs
        self._request("POST", "/complete", payload)

    def heartbeat(self, worker: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/heartbeat", {"worker": worker})

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        return self._request("POST", f"/runs/{run_id}/cancel", {})

    def run_status(self, run_id: str) -> str:
        try:
            return self._request("GET", f"/runs/{run_id}/status").get("status", "missing")
        except Exception:
            return "missing"

    def run_jobs(self, run_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/runs/{run_id}/jobs").get("jobs", [])

    def cluster(self) -> dict[str, Any]:
        return self._request("GET", "/cluster")

    def events(self, run_id: str, after: int, wait: float = 0.0) -> dict[str, Any]:
        """A run's events after ``after``. With ``wait`` the answer for a running run takes
        that long and the answer that ends the run comes at once, so the reader's loop is
        ``while running: events(..., wait=0.5)`` with no sleep of its own. A controller that
        holds the request has spent the wait already; one too old to hold answers at once,
        and the rest is slept here so it is polled no faster than before."""
        start = time.monotonic()
        answer = self._request("GET", f"/runs/{run_id}/events?after={after}"
                               + (f"&wait={wait}" if wait else ""))
        if answer.get("status") == "running":
            time.sleep(max(0.0, wait - (time.monotonic() - start)))
        return answer

    def results(self, run_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/runs/{run_id}/results").get("results", [])

    def job_outputs(self, run_id: str, job_id: str) -> dict[str, str]:
        return self._request("GET", f"/runs/{run_id}/jobs/{job_id}/outputs").get("outputs", {})


def connect_controller(url: str) -> tuple[ControllerClient, int]:
    """Open a client on ``url`` and refuse a controller that has no workers.

    Returns ``(client, online_workers)``. The four gating entrypoints share it: `embed
    --controller` and the boltzgen, rfd3 and pxdesign design paths. Each carried its own
    copy, which is how one condition ended up with two wordings and two exception types.

    Zero workers is a refusal, not a warning. A run created against an empty controller
    sits queued forever and the caller polls it forever.

    `predict --controller` (``_stream_via_controller``) deliberately does NOT gate here.
    It reads the same count for its progress display and stays lenient, because the
    platform submits through it and does its own admission control.
    """
    # One attempt for the probe. Nothing has started yet, so a wrong URL should say so
    # now rather than after the read backoff; the retry is for a run already committed.
    client = ControllerClient(url, read_attempts=1)
    try:
        online = int(client.cluster().get("online_workers") or 0)
    except Exception as exc:
        raise ControllerUnreachable(f"Cannot reach controller at {url}: {exc}") from exc
    if online < 1:
        raise ControllerUnreachable(
            f"No workers connected to {url}. Start a pool with `tt-bio controller`, "
            f"or start workers against it with `tt-bio worker --connect {url}`.")
    client.read_attempts = ControllerClient.READ_ATTEMPTS
    return client, online


def designs_per_job(num_designs: int, workers: int, *, floor: int = 1, cap: int | None = None) -> int:
    """How many designs of a run one job carries, for every design model with a batch axis.

    A job is what one chip leases, so this is the batch a chip runs. The run spreads over the
    workers the controller has, ``ceil(num_designs / workers)`` a job: a run with no more designs
    than workers gets a chip a design and finishes soonest, and one with more would queue the
    rest anyway, so its chips batch them and the batch's shared passes come off the bill.

    ``floor`` is the batch a model says is nearly free at this shape (a chip is launch-bound and
    a second design barely moves its time); below it a job fills a chip before it takes another.
    ``cap`` bounds a job's lease, so a long run hands its chips back between jobs and the fair
    scheduler can give one to somebody else.
    """
    n = max(1, int(num_designs))
    per_job = max(int(floor), -(-n // max(1, int(workers))))
    return max(1, min(per_job, n, int(cap) if cap else n))


class HttpProgressQueue:
    """Queue-like adapter that forwards worker progress to the controller."""

    def __init__(self, client: ControllerClient, run_id: str, worker_id: str):
        self.client = client
        self.run_id = run_id
        self.worker_id = worker_id

    def put_nowait(self, event: dict[str, Any]) -> None:
        try:
            self.client.event(self.run_id, self.worker_id, event)
        except Exception:
            pass


def _input_bytes(path: Path) -> bytes:
    """An input file's bytes as they leave for a worker, with every relative ``file:`` made absolute.

    ``file:`` in an input (a ligand's 3D file, af2ig's ``target.file``) is relative to the input, and the worker
    reads a copy of the input in a directory of its own, where a relative path names nothing. An input without
    one leaves byte for byte as it is.
    """
    raw = path.read_bytes()
    if path.suffix.lower() not in (".yaml", ".yml") or b"file" not in raw:
        return raw
    import yaml

    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw      # the model's reader says what is wrong with it
    moved = False

    def walk(node):
        nonlocal moved
        if isinstance(node, dict):
            ref = node.get("file")
            if isinstance(ref, str) and ref.strip() and not Path(ref).expanduser().is_absolute():
                node["file"], moved = str((path.parent / ref).resolve()), True
            node = list(node.values())
        for child in node if isinstance(node, list) else ():
            walk(child)

    walk(doc)
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True).encode() if moved else raw


def job_payloads(jobs: list[Any]) -> list[dict[str, str]]:
    """Build self-contained job dicts that carry the input file bytes.

    Each entry is ``{"id": <stem>, "name": <filename>, "input_b64": <base64>}``
    so a worker can run the job without sharing a filesystem with the controller.
    An input staged from upstream Protenix / Mol-1 JSON also carries its sidecar
    (``sidecar_b64``): its MSAs live there, and a worker without it searches instead.
    """
    from tt_bio.protenix_json import sidecar_path

    payloads: list[dict[str, str]] = []
    for job in jobs:
        path = Path(job.path)
        side = sidecar_path(path)
        payloads.append({
            "id": job.id,
            "name": path.name,
            "input_b64": base64.b64encode(_input_bytes(path)).decode("ascii"),
            **({"sidecar_b64": base64.b64encode(side.read_bytes()).decode("ascii")}
               if side is not None and side.exists() else {}),
        })
    return payloads


def worker_payload(worker: Any) -> dict[str, Any]:
    return asdict(worker) | {"label": worker.label}
