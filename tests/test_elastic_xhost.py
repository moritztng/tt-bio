"""Multi-process unit tests for elastic cross-host TCP ring drop-out & recovery.

Exercises real OS subprocesses (``spawn``) with ``SIGKILL``, wedged sockets,
rank-0 drop-out promotion, Trigger B solo-NaN culprit eviction, two-phase
commit, atomic ``1/GBS`` rescaling, SHM preservation across rebuild, zero
duplicate DataLoader shards, mandatory post-shrink consensus, and
``min_healthy_galaxies`` clean abort.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import signal
import socket
import time
from pathlib import Path

import numpy as np
import pytest

from tt_bio.train.rfd4_data import MetricsLogger
from tt_bio.train.xhost import (
    ElasticEvictedError,
    ElasticMinHostsError,
    ElasticRingReducer,
    ElasticShardTracker,
    RingPeerError,
    _classify_peer_error,
    compute_elastic_examples,
    compute_elastic_grad_scale,
    sync_step_commit,
    sync_step_finite_vec,
)


def _alloc_ring_ports(n: int, ctrl_offset: int = 100) -> list[tuple[str, int]]:
    """Allocate ``n`` loopback (data_port, data_port + ctrl_offset) pairs that are free."""
    hosts: list[tuple[str, int]] = []
    used: set[int] = set()
    # Pick ephemeral ports and ensure port + ctrl_offset is also bindable.
    for _ in range(n):
        for _attempt in range(200):
            s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s1.bind(("127.0.0.1", 0))
                p = s1.getsockname()[1]
                cp = p + ctrl_offset
                if p in used or cp in used or cp > 65000:
                    continue
                s2.bind(("127.0.0.1", cp))
                used.add(p)
                used.add(cp)
                hosts.append(("127.0.0.1", p))
                break
            except OSError:
                continue
            finally:
                s1.close()
                s2.close()
        else:
            raise RuntimeError("failed to allocate free port pair for elastic ring test")
    return hosts


def _synthetic_grad(slot: int, n_elems: int = 4096) -> np.ndarray:
    """Deterministic per-slot fp32 gradient vector."""
    rng = np.random.default_rng(10_000 + int(slot))
    return rng.standard_normal(n_elems).astype(np.float32)


def _state_digest(w: np.ndarray, m: np.ndarray, ema: np.ndarray, opt_step: int) -> str:
    h = hashlib.sha256()
    h.update(int(opt_step).to_bytes(8, "little"))
    h.update(w.astype(np.float32, copy=False).tobytes())
    h.update(m.astype(np.float32, copy=False).tobytes())
    h.update(ema.astype(np.float32, copy=False).tobytes())
    return h.hexdigest()[:16]


def _adam_step_inplace(
    w: np.ndarray,
    m: np.ndarray,
    ema: np.ndarray,
    g: np.ndarray,
    *,
    lr: float = 1e-2,
    beta1: float = 0.9,
    ema_decay: float = 0.99,
) -> None:
    m[:] = beta1 * m + (1.0 - beta1) * g
    w[:] = w - lr * m
    ema[:] = ema_decay * ema + (1.0 - ema_decay) * w


# ---------------------------------------------------------------------------
# Subprocess worker for full miniature elastic training loop
# ---------------------------------------------------------------------------

def _elastic_train_worker(cfg: dict, result_q) -> None:
    """Run a realistic multi-step elastic loop in an isolated OS process."""
    rank0_id = int(cfg["orig_rank"])
    hosts = [tuple(h) for h in cfg["hosts"]]
    total_steps = int(cfg["total_steps"])
    local_bs = int(cfg.get("local_bs", 128))
    n_elems = int(cfg.get("n_elems", 4096))
    use_subprocess = bool(cfg.get("use_subprocess", True))
    timeout = float(cfg.get("timeout", 3.0))
    ctrl_offset = int(cfg.get("ctrl_offset", 100))
    min_healthy = int(cfg.get("min_healthy_galaxies", 1))
    max_nan = int(cfg.get("max_consecutive_nan_skips", 3))
    probe_window = float(cfg.get("probe_window_s", 0.5))
    metrics_path = Path(cfg["metrics_dir"]) / f"rank{rank0_id}.metrics.jsonl"
    ready_dir = Path(cfg["ready_dir"])
    fault = cfg.get("fault") or {}

    ring = ElasticRingReducer(
        rank0_id,
        hosts,
        timeout=timeout,
        streams=4,
        use_subproc=use_subprocess,
        use_async=True,
        min_healthy_galaxies=min_healthy,
        max_consecutive_nan_skips=max_nan,
        ctrl_port_offset=ctrl_offset,
        handshake_timeout=10.0,
        probe_window_s=probe_window,
    )
    mlog = MetricsLogger(metrics_path)
    tracker = ElasticShardTracker(host_rank=ring.rank, host_world=ring.world, start_step=0)

    w = np.ones(n_elems, dtype=np.float32) * 0.5
    m = np.zeros(n_elems, dtype=np.float32)
    ema = w.copy()
    opt_step = 0
    cumulative_examples = 0
    force_post_shrink_cons = False
    shrink_events: list[dict] = []
    shrink_latencies: list[float] = []
    seen_slots: list[tuple[int, int]] = []  # (step_1based, slot)
    step_records: list[dict] = []
    shm_tensor = None
    shm_ptr_before = None
    shm_ptr_after = None

    if hasattr(ring, "alloc_shared_tensor"):
        import torch
        shm_tensor = ring.alloc_shared_tensor(("test_grad",), (n_elems,), torch.float32)
        shm_ptr_before = int(shm_tensor.data_ptr())

    outcome = "ok"
    err_type = ""
    err_msg = ""

    try:
        # Signal parent that worker is initialized and connected.
        (ready_dir / f"init_{rank0_id}.pid").write_text(str(os.getpid()))

        for step in range(total_steps):
            step_1 = step + 1
            active_hosts = ring.world
            cur_rank = ring.rank
            slot = tracker.slot(step)

            # Signal parent when entering a fault-target step so parent can SIGKILL cleanly mid-step.
            if fault.get("signal_step") == step_1:
                (ready_dir / f"step_{step_1}_r{rank0_id}.ready").write_text(str(os.getpid()))

            # Fault injection: stall on a target step (simulates wedged C++ TT-Metal op).
            if fault.get("kind") == "hang" and step_1 == fault.get("step"):
                time.sleep(float(fault.get("sleep_s", 4.0)))
                # After waking up, try to participate -> will get timeout/EOF -> try shrink -> evicted.

            # Fault injection: SIGKILL wait gate so parent kills this rank mid-allreduce.
            if fault.get("kind") == "wait_for_kill" and step_1 == fault.get("step"):
                (ready_dir / f"killme_step{step_1}_r{rank0_id}.pid").write_text(str(os.getpid()))
                # Enter the ring so siblings are actively waiting on us, then block until SIGKILLed.
                time.sleep(float(fault.get("pre_delay_s", 0.05)))
                time.sleep(30.0)

            # Optional per-step pace so healthy survivors stay alive while a wedged peer wakes up.
            if fault.get("step_delay_s"):
                time.sleep(float(fault["step_delay_s"]))

            # Compute local gradient scaled by 1 / (local_bs * active_hosts).
            grad_scale = compute_elastic_grad_scale(local_bs, 1, 1, active_hosts)
            local_grad = _synthetic_grad(slot, n_elems) * float(grad_scale * local_bs)

            # Fault injection: NaN loss on specific steps.
            local_ok = True
            if fault.get("kind") == "nan" and step_1 in set(fault.get("steps", ())):
                local_ok = False

            # Phase 0: sync_step_finite_vec (Trigger A & Trigger B).
            try:
                all_ok, nan_ranks = sync_step_finite_vec(local_ok, ring)
            except RingPeerError as pe:
                t_sh = time.perf_counter()
                ev = ring.shrink(step=step_1, opt_step=opt_step, reason=_classify_peer_error(pe))
                shrink_latencies.append(time.perf_counter() - t_sh)
                ev["examples_this_step"] = compute_elastic_examples(local_bs, 1, 1, ring.world)
                mlog.log_event(ev)
                shrink_events.append(ev)
                tracker.on_shrink(step + 1, ring.rank, ring.world)
                force_post_shrink_cons = True
                continue

            culprit_id = ring.observe_nan_ranks(nan_ranks)
            if culprit_id is not None:
                if culprit_id == ring.self_id:
                    raise ElasticEvictedError(f"evicted solo nan culprit rank {ring.rank} at step {step_1}")
                t_sh = time.perf_counter()
                ev = ring.shrink(
                    step=step_1, opt_step=opt_step, reason="nan_culprit", exclude_ids=(culprit_id,),
                )
                shrink_latencies.append(time.perf_counter() - t_sh)
                ev["examples_this_step"] = compute_elastic_examples(local_bs, 1, 1, ring.world)
                mlog.log_event(ev)
                shrink_events.append(ev)
                tracker.on_shrink(step + 1, ring.rank, ring.world)
                force_post_shrink_cons = True
                continue

            if not all_ok:
                # Non-culprit NaN step skip: 0 weight/moment/EMA mutation, 0 examples.
                row = {
                    "step": step_1,
                    "loss": float("nan"),
                    "lr": 1e-2,
                    "grad_norm": float("nan"),
                    "step_s": 0.01,
                    "host_rank": ring.rank,
                    "host_world": ring.world,
                    "examples_this_step": 0,
                    "cumulative_examples": cumulative_examples,
                    "skipped_nan": True,
                }
                mlog.log(row)
                step_records.append(row)
                continue

            # Phase 1 + Phase 2: All-reduce gradients + two-phase commit BEFORE opt.step().
            try:
                if shm_tensor is not None:
                    shm_arr = shm_tensor.numpy()
                    shm_arr[:] = local_grad
                    ring.submit("g0", shm_arr, in_place=True)
                    reduced_g = ring.wait("g0").copy()
                    shm_ptr_after = int(shm_tensor.data_ptr())
                else:
                    ring.submit("g0", local_grad)
                    reduced_g = ring.wait("g0").copy()

                if fault.get("kind") == "abort_commit" and step_1 == fault.get("step"):
                    commit_ok = sync_step_commit(False, ring)
                elif fault.get("kind") == "kill_at_commit" and step_1 == fault.get("step"):
                    (ready_dir / f"killme_commit_step{step_1}_r{rank0_id}.pid").write_text(str(os.getpid()))
                    time.sleep(30.0)
                    commit_ok = False
                else:
                    commit_ok = sync_step_commit(True, ring)
            except RingPeerError as pe:
                t_sh = time.perf_counter()
                ev = ring.shrink(step=step_1, opt_step=opt_step, reason=_classify_peer_error(pe))
                shrink_latencies.append(time.perf_counter() - t_sh)
                ev["examples_this_step"] = compute_elastic_examples(local_bs, 1, 1, ring.world)
                mlog.log_event(ev)
                shrink_events.append(ev)
                tracker.on_shrink(step + 1, ring.rank, ring.world)
                force_post_shrink_cons = True
                continue

            if not commit_ok:
                # Two-phase commit aborted cleanly: all hosts discard step identically.
                continue

            # Mutate weights/moments/EMA ONLY after two-phase commit succeeded!
            _adam_step_inplace(w, m, ema, reduced_g)
            opt_step += 1
            seen_slots.append((step_1, slot))
            ex_step = compute_elastic_examples(local_bs, 1, 1, ring.world)
            cumulative_examples += ex_step
            dig = _state_digest(w, m, ema, opt_step)

            post_cons_ok = None
            if force_post_shrink_cons:
                if ring.world > 1:
                    ring.check_equal(bytes.fromhex(dig))
                post_cons_ok = True
                force_post_shrink_cons = False

            row = {
                "step": step_1,
                "loss": float(np.mean(w * w)),
                "lr": 1e-2,
                "grad_norm": float(np.linalg.norm(reduced_g)),
                "step_s": 0.01,
                "host_rank": ring.rank,
                "host_world": ring.world,
                "examples_this_step": ex_step,
                "cumulative_examples": cumulative_examples,
                "master_digest": dig,
                "opt_step": opt_step,
                **({"post_shrink_consensus_ok": post_cons_ok} if post_cons_ok is not None else {}),
            }
            mlog.log(row)
            step_records.append(row)

    except ElasticEvictedError as exc:
        outcome = "evicted"
        err_type = type(exc).__name__
        err_msg = str(exc)
    except ElasticMinHostsError as exc:
        outcome = "min_hosts_abort"
        err_type = type(exc).__name__
        err_msg = str(exc)
    except Exception as exc:
        outcome = "error"
        err_type = type(exc).__name__
        err_msg = repr(exc)
    finally:
        mlog.close()
        ring.close()

    result_q.put(
        {
            "orig_rank": rank0_id,
            "final_rank": ring.rank,
            "final_world": ring.world,
            "outcome": outcome,
            "err_type": err_type,
            "err_msg": err_msg,
            "opt_step": opt_step,
            "digest": _state_digest(w, m, ema, opt_step),
            "weights": w.copy(),
            "cumulative_examples": cumulative_examples,
            "seen_slots": seen_slots,
            "shrink_events": shrink_events,
            "shrink_latencies": shrink_latencies,
            "step_records": step_records,
            "metrics_path": str(metrics_path),
            "shm_ptr_before": shm_ptr_before,
            "shm_ptr_after": shm_ptr_after,
        }
    )


def _wait_file(path: Path, timeout: float = 15.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            txt = path.read_text().strip()
            if txt:
                return txt
        time.sleep(0.02)
    raise TimeoutError(f"timed out waiting for {path}")


def _reference_weights(slots_by_step: list[list[int]], n_elems: int = 4096) -> tuple[np.ndarray, str]:
    """Compute exact single-process reference weights for the given per-step host slots."""
    w = np.ones(n_elems, dtype=np.float32) * 0.5
    m = np.zeros(n_elems, dtype=np.float32)
    ema = w.copy()
    opt_step = 0
    for step_slots in slots_by_step:
        h = len(step_slots)
        g_sum = np.zeros(n_elems, dtype=np.float32)
        for sl in step_slots:
            g_sum += _synthetic_grad(sl, n_elems) * float(1.0 / float(h))
        _adam_step_inplace(w, m, ema, g_sum)
        opt_step += 1
    return w, _state_digest(w, m, ema, opt_step)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_elastic_shard_tracker_zero_duplicates_and_accounting(tmp_path):
    """Shard tracker guarantees zero duplicate slots across 6->5->4->1 shrinks + rank-0 death."""
    # Track 6 hosts; shrink 6->5 at step 4 (drop rank 5), 5->4 at step 7 (drop rank 0!), 4->1 at step 10.
    trackers = {i: ElasticShardTracker(host_rank=i, host_world=6, start_step=0) for i in range(6)}
    seen_all: set[int] = set()

    # Steps 0..3 with 6 hosts: must match step * 6 + rank bit-for-bit.
    for s in range(4):
        for r, tr in trackers.items():
            sl = tr.slot(s)
            assert sl == s * 6 + r
            assert sl not in seen_all
            seen_all.add(sl)

    # Drop host 5 -> 5 survivors (ranks 0..4) starting at step 4.
    del trackers[5]
    for new_r, orig_id in enumerate(sorted(trackers)):
        trackers[orig_id].on_shrink(next_step=4, new_host_rank=new_r, new_host_world=5)
    for s in range(4, 7):
        for tr in trackers.values():
            sl = tr.slot(s)
            assert sl not in seen_all, f"duplicate slot {sl} after 6->5 shrink"
            seen_all.add(sl)

    # Drop host 0 (rank 0!) -> 4 survivors (orig 1..4 become ranks 0..3) starting at step 7.
    del trackers[0]
    for new_r, orig_id in enumerate(sorted(trackers)):
        trackers[orig_id].on_shrink(next_step=7, new_host_rank=new_r, new_host_world=4)
    for s in range(7, 10):
        for tr in trackers.values():
            sl = tr.slot(s)
            assert sl not in seen_all, f"duplicate slot {sl} after 5->4 rank-0 drop"
            seen_all.add(sl)

    # Drop to 1 survivor starting at step 10.
    for drop_id in (2, 3, 4):
        del trackers[drop_id]
    trackers[1].on_shrink(next_step=10, new_host_rank=0, new_host_world=1)
    for s in range(10, 15):
        sl = trackers[1].slot(s)
        assert sl not in seen_all
        seen_all.add(sl)

    # Exact GBS & 1/GBS scaling invariant: 6->5->4 => 768->640->512.
    assert compute_elastic_examples(32, 4, 1, 6) == 768
    assert compute_elastic_examples(32, 4, 1, 5) == 640
    assert compute_elastic_examples(32, 4, 1, 4) == 512
    assert compute_elastic_grad_scale(32, 4, 1, 6) == pytest.approx(1.0 / 768.0)
    assert compute_elastic_grad_scale(32, 4, 1, 5) == pytest.approx(1.0 / 640.0)
    assert compute_elastic_grad_scale(32, 4, 1, 4) == pytest.approx(1.0 / 512.0)

    # MetricsLogger event + step accounting format.
    mpath = tmp_path / "metrics.jsonl"
    ml = MetricsLogger(mpath)
    ev = {
        "event": "ring_shrink",
        "step": 78500,
        "dropped_hosts": ["10.82.97.34"],
        "alive_hosts": ["10.82.97.47", "10.82.97.46", "10.82.97.44", "10.82.97.33"],
        "new_rank0": "10.82.97.47",
        "reason": "peer_timeout",
        "old_num_hosts": 5,
        "new_num_hosts": 4,
        "examples_this_step": 512,
    }
    ml.log_event(ev)
    ml.log({
        "step": 78501, "loss": 1.23, "lr": 1e-4, "grad_norm": 0.5, "step_s": 1.3,
        "host_world": 4, "host_rank": 0, "examples_this_step": 512,
        "cumulative_examples": 512, "post_shrink_consensus_ok": True,
    })
    ml.close()
    lines = [json.loads(ln) for ln in mpath.read_text().splitlines()]
    assert "timestamp" in lines[0]
    assert {k: v for k, v in lines[0].items() if k != "timestamp"} == ev
    assert lines[1]["examples_this_step"] == 512
    assert lines[1]["cumulative_examples"] == 512
    assert lines[1]["post_shrink_consensus_ok"] is True


def test_sigkill_mid_step_cascade_3_to_2_to_1_subprocess_backend(tmp_path):
    """Mid-step SIGKILL 3->2->1 on SubprocessRingReducer: <5s shrink, exact 1/GBS, 0 dupes, SHM preserved."""
    ctx = mp.get_context("spawn")
    hosts = _alloc_ring_ports(3)
    ready_dir = tmp_path / "ready"
    metrics_dir = tmp_path / "metrics"
    ready_dir.mkdir()
    metrics_dir.mkdir()
    q = ctx.Queue()

    faults = {
        0: {},
        1: {"kind": "wait_for_kill", "step": 5},  # killed during step 5 (2 -> 1)
        2: {"kind": "wait_for_kill", "step": 2},  # killed during step 2 (3 -> 2)
    }
    procs = {}
    for r in range(3):
        cfg = {
            "orig_rank": r,
            "hosts": hosts,
            "total_steps": 7,
            "local_bs": 128,
            "use_subprocess": True,
            "timeout": 2.0,
            "min_healthy_galaxies": 1,
            "probe_window_s": 0.4,
            "ready_dir": str(ready_dir),
            "metrics_dir": str(metrics_dir),
            "fault": faults[r],
        }
        p = ctx.Process(target=_elastic_train_worker, args=(cfg, q))
        p.start()
        procs[r] = p

    # Kill rank 2 mid-step 2 (3 -> 2).
    pid_r2 = int(_wait_file(ready_dir / "killme_step2_r2.pid", timeout=20.0))
    os.kill(pid_r2, signal.SIGKILL)
    procs[2].join(timeout=10.0)
    assert procs[2].exitcode == -signal.SIGKILL

    # Kill rank 1 mid-step 5 (2 -> 1).
    pid_r1 = int(_wait_file(ready_dir / "killme_step5_r1.pid", timeout=20.0))
    os.kill(pid_r1, signal.SIGKILL)
    procs[1].join(timeout=10.0)
    assert procs[1].exitcode == -signal.SIGKILL

    procs[0].join(timeout=20.0)
    assert procs[0].exitcode == 0

    res0 = q.get(timeout=5.0)
    assert res0["outcome"] == "ok", res0
    assert res0["final_rank"] == 0
    assert res0["final_world"] == 1
    assert len(res0["shrink_events"]) == 2
    assert all(lat < 5.0 for lat in res0["shrink_latencies"]), f"shrink > 5s: {res0['shrink_latencies']}"

    # SHM buffer address MUST be preserved across both rebuilds (zero reallocation).
    assert res0["shm_ptr_before"] is not None
    assert res0["shm_ptr_after"] == res0["shm_ptr_before"]

    # Validate exact ring_shrink JSON events in metrics.jsonl.
    ev1, ev2 = res0["shrink_events"]
    assert ev1["event"] == "ring_shrink"
    assert ev1["old_num_hosts"] == 3 and ev1["new_num_hosts"] == 2
    assert ev1["examples_this_step"] == 256
    assert ev1["new_rank0"] == f"{hosts[0][0]}:{hosts[0][1]}"
    assert ev1["dropped_hosts"] == [f"{hosts[2][0]}:{hosts[2][1]}"]

    assert ev2["event"] == "ring_shrink"
    assert ev2["old_num_hosts"] == 2 and ev2["new_num_hosts"] == 1
    assert ev2["examples_this_step"] == 128
    assert ev2["new_rank0"] == f"{hosts[0][0]}:{hosts[0][1]}"
    assert ev2["dropped_hosts"] == [f"{hosts[1][0]}:{hosts[1][1]}"]

    # Mandatory post-shrink consensus ran on steps 3 and 6 (first completed step after each shrink).
    post_cons_steps = [r["step"] for r in res0["step_records"] if r.get("post_shrink_consensus_ok")]
    assert post_cons_steps == [3, 6]

    # Exact completed steps: step 1 (3 hosts = 384), steps 3,4 (2 hosts = 256 each), steps 6,7 (1 host = 128 each).
    assert res0["opt_step"] == 5
    assert res0["cumulative_examples"] == 384 + 256 * 2 + 128 * 2

    # Exact 1/GBS parity against independent reference:
    # Step 1: 3 hosts -> slots [0, 1, 2]
    # Step 2: aborted -> 0 mutation
    # Step 3: 2 hosts, offset 6 -> slots [6, 7]
    # Step 4: 2 hosts, offset 6 -> slots [8, 9]
    # Step 5: aborted -> 0 mutation
    # Step 6: 1 host, offset 12 -> slot [12]
    # Step 7: 1 host, offset 12 -> slot [13]
    ref_w, ref_dig = _reference_weights([[0, 1, 2], [6, 7], [8, 9], [12], [13]])
    np.testing.assert_allclose(res0["weights"], ref_w, atol=1e-6, rtol=1e-6)


def test_sigkill_rank0_promotes_new_rank0_and_consensus(tmp_path):
    """Rank-0 SIGKILL promotes lowest surviving rank to new rank-0 with bit-exact consensus."""
    ctx = mp.get_context("spawn")
    hosts = _alloc_ring_ports(3)
    ready_dir = tmp_path / "ready"
    metrics_dir = tmp_path / "metrics"
    ready_dir.mkdir()
    metrics_dir.mkdir()
    q = ctx.Queue()

    faults = {
        0: {"kind": "wait_for_kill", "step": 2},  # Rank-0 dies mid-step 2!
        1: {},
        2: {},
    }
    procs = {}
    for r in range(3):
        cfg = {
            "orig_rank": r,
            "hosts": hosts,
            "total_steps": 5,
            "local_bs": 128,
            "use_subprocess": False,  # Exercises AsyncRingReducer backend as well.
            "timeout": 2.0,
            "min_healthy_galaxies": 2,
            "probe_window_s": 0.4,
            "ready_dir": str(ready_dir),
            "metrics_dir": str(metrics_dir),
            "fault": faults[r],
        }
        p = ctx.Process(target=_elastic_train_worker, args=(cfg, q))
        p.start()
        procs[r] = p

    pid_r0 = int(_wait_file(ready_dir / "killme_step2_r0.pid", timeout=20.0))
    os.kill(pid_r0, signal.SIGKILL)
    procs[0].join(timeout=10.0)
    assert procs[0].exitcode == -signal.SIGKILL

    for r in (1, 2):
        procs[r].join(timeout=20.0)
        assert procs[r].exitcode == 0

    results = {res["orig_rank"]: res for res in (q.get(timeout=5.0), q.get(timeout=5.0))}
    r1, r2 = results[1], results[2]
    assert r1["outcome"] == "ok" and r2["outcome"] == "ok", (r1["err_msg"], r2["err_msg"])
    assert r1["final_rank"] == 0 and r2["final_rank"] == 1
    assert r1["final_world"] == 2 and r2["final_world"] == 2
    assert all(lat < 5.0 for lat in r1["shrink_latencies"] + r2["shrink_latencies"])

    # Promoted rank-0 emitted exact ring_shrink event naming itself as new_rank0.
    ev = r1["shrink_events"][0]
    assert ev["new_rank0"] == f"{hosts[1][0]}:{hosts[1][1]}"
    assert ev["dropped_hosts"] == [f"{hosts[0][0]}:{hosts[0][1]}"]
    assert ev["alive_hosts"] == [f"{hosts[1][0]}:{hosts[1][1]}", f"{hosts[2][0]}:{hosts[2][1]}"]
    assert ev["old_num_hosts"] == 3 and ev["new_num_hosts"] == 2
    assert ev["examples_this_step"] == 256

    # Bit-exact survivor consensus + exact 1/GBS parity + zero duplicate slots!
    assert r1["digest"] == r2["digest"]
    assert r1["opt_step"] == r2["opt_step"] == 4
    assert r1["cumulative_examples"] == r2["cumulative_examples"] == 384 + 256 * 3
    all_slots = [sl for _, sl in r1["seen_slots"]] + [sl for _, sl in r2["seen_slots"]]
    assert len(all_slots) == len(set(all_slots)), f"duplicate slots detected: {all_slots}"

    ref_w, _ = _reference_weights([[0, 1, 2], [6, 7], [8, 9], [10, 11]])
    np.testing.assert_allclose(r1["weights"], ref_w, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(r1["weights"], r2["weights"])


def test_hung_socket_stall_triggers_bounded_timeout_shrink(tmp_path):
    """Wedged peer (open socket, main thread stuck) excluded via bounded timeout; gets evicted later."""
    ctx = mp.get_context("spawn")
    hosts = _alloc_ring_ports(3)
    ready_dir = tmp_path / "ready"
    metrics_dir = tmp_path / "metrics"
    ready_dir.mkdir()
    metrics_dir.mkdir()
    q = ctx.Queue()

    faults = {
        0: {"step_delay_s": 0.4},
        1: {"step_delay_s": 0.4},
        2: {"kind": "hang", "step": 2, "sleep_s": 2.2},
    }
    procs = {}
    for r in range(3):
        cfg = {
            "orig_rank": r,
            "hosts": hosts,
            "total_steps": 6,
            "local_bs": 128,
            "use_subprocess": True,
            "timeout": 1.0,
            "min_healthy_galaxies": 2,
            "probe_window_s": 0.3,
            "ready_dir": str(ready_dir),
            "metrics_dir": str(metrics_dir),
            "fault": faults[r],
        }
        p = ctx.Process(target=_elastic_train_worker, args=(cfg, q))
        p.start()
        procs[r] = p

    for r in range(3):
        procs[r].join(timeout=25.0)
        assert procs[r].exitcode == 0

    results = {res["orig_rank"]: res for res in (q.get(timeout=5.0), q.get(timeout=5.0), q.get(timeout=5.0))}
    assert results[0]["outcome"] == "ok", results[0]["err_msg"]
    assert results[1]["outcome"] == "ok", results[1]["err_msg"]
    assert results[2]["outcome"] == "evicted", results[2]
    assert results[0]["final_world"] == 2 and results[1]["final_world"] == 2
    assert results[0]["digest"] == results[1]["digest"]
    assert results[0]["shrink_events"][0]["reason"] == "peer_timeout"
    assert results[0]["shrink_latencies"][0] < 5.0


def test_trigger_b_single_host_nan_culprit_evicted_multi_host_nan_not_evicted(tmp_path):
    """3 consecutive solo nan_local steps evict culprit; simultaneous multi-host NaN does NOT evict."""
    ctx = mp.get_context("spawn")
    hosts = _alloc_ring_ports(3)
    ready_dir = tmp_path / "ready"
    metrics_dir = tmp_path / "metrics"
    ready_dir.mkdir()
    metrics_dir.mkdir()
    q = ctx.Queue()

    # Step 2: ranks 1 & 2 BOTH report NaN -> multi-host NaN must NOT evict.
    # Steps 3, 4, 5: rank 2 ALONE reports NaN (3 consecutive) -> evicted on step 5!
    faults = {
        0: {},
        1: {"kind": "nan", "steps": [2]},
        2: {"kind": "nan", "steps": [2, 3, 4, 5]},
    }
    procs = {}
    for r in range(3):
        cfg = {
            "orig_rank": r,
            "hosts": hosts,
            "total_steps": 7,
            "local_bs": 128,
            "use_subprocess": True,
            "timeout": 2.0,
            "min_healthy_galaxies": 2,
            "max_consecutive_nan_skips": 3,
            "probe_window_s": 0.4,
            "ready_dir": str(ready_dir),
            "metrics_dir": str(metrics_dir),
            "fault": faults[r],
        }
        p = ctx.Process(target=_elastic_train_worker, args=(cfg, q))
        p.start()
        procs[r] = p

    for r in range(3):
        procs[r].join(timeout=25.0)
        assert procs[r].exitcode == 0

    results = {res["orig_rank"]: res for res in (q.get(timeout=5.0), q.get(timeout=5.0), q.get(timeout=5.0))}
    r0, r1, r2 = results[0], results[1], results[2]
    assert r0["outcome"] == "ok" and r1["outcome"] == "ok", (r0["err_msg"], r1["err_msg"])
    assert r2["outcome"] == "evicted"
    assert len(r0["shrink_events"]) == 1
    ev = r0["shrink_events"][0]
    assert ev["reason"] == "nan_culprit"
    assert ev["step"] == 5
    assert ev["dropped_hosts"] == [f"{hosts[2][0]}:{hosts[2][1]}"]
    assert ev["old_num_hosts"] == 3 and ev["new_num_hosts"] == 2
    assert r0["shrink_latencies"][0] < 5.0
    assert r0["digest"] == r1["digest"]
    # Completed steps: step 1 (3 hosts), steps 6 & 7 (2 hosts); steps 2,3,4,5 skipped with 0 corruption!
    assert r0["opt_step"] == r1["opt_step"] == 3
    assert r0["cumulative_examples"] == 384 + 256 * 2


def test_two_phase_commit_prevents_split_brain_on_abort_and_kill(tmp_path):
    """Two-phase commit discards step identically on abort AND on mid-commit SIGKILL (0 split-brain)."""
    ctx = mp.get_context("spawn")
    hosts = _alloc_ring_ports(3)
    ready_dir = tmp_path / "ready"
    metrics_dir = tmp_path / "metrics"
    ready_dir.mkdir()
    metrics_dir.mkdir()
    q = ctx.Queue()

    # Step 2: rank 2 votes abort in sync_step_commit -> all 3 discard step 2 identically.
    # Step 3: rank 2 is SIGKILLed right at sync_step_commit -> ranks 0 & 1 discard step 3, shrink 3->2!
    faults = {
        0: {},
        1: {},
        2: {"kind": "kill_at_commit", "step": 3},
    }
    # Also test explicit abort on step 2 by setting rank 1 to abort_commit on step 2!
    faults[1] = {"kind": "abort_commit", "step": 2}

    procs = {}
    for r in range(3):
        cfg = {
            "orig_rank": r,
            "hosts": hosts,
            "total_steps": 5,
            "local_bs": 128,
            "use_subprocess": False,
            "timeout": 1.5,
            "min_healthy_galaxies": 2,
            "probe_window_s": 0.4,
            "ready_dir": str(ready_dir),
            "metrics_dir": str(metrics_dir),
            "fault": faults[r],
        }
        p = ctx.Process(target=_elastic_train_worker, args=(cfg, q))
        p.start()
        procs[r] = p

    pid_r2 = int(_wait_file(ready_dir / "killme_commit_step3_r2.pid", timeout=20.0))
    os.kill(pid_r2, signal.SIGKILL)
    procs[2].join(timeout=10.0)
    assert procs[2].exitcode == -signal.SIGKILL

    for r in (0, 1):
        procs[r].join(timeout=20.0)
        assert procs[r].exitcode == 0

    results = {res["orig_rank"]: res for res in (q.get(timeout=5.0), q.get(timeout=5.0))}
    r0, r1 = results[0], results[1]
    assert r0["outcome"] == "ok" and r1["outcome"] == "ok", (r0["err_msg"], r1["err_msg"])
    assert r0["digest"] == r1["digest"]
    # Step 1 committed, step 2 aborted cleanly, step 3 killed before commit & discarded, steps 4 & 5 committed.
    assert r0["opt_step"] == r1["opt_step"] == 3
    assert r0["cumulative_examples"] == 384 + 256 * 2


def test_min_healthy_galaxies_clean_abort(tmp_path):
    """Survivor aborts cleanly with ElasticMinHostsError when count drops below min_healthy_galaxies."""
    ctx = mp.get_context("spawn")
    hosts = _alloc_ring_ports(2)
    ready_dir = tmp_path / "ready"
    metrics_dir = tmp_path / "metrics"
    ready_dir.mkdir()
    metrics_dir.mkdir()
    q = ctx.Queue()

    faults = {
        0: {},
        1: {"kind": "wait_for_kill", "step": 2},
    }
    procs = {}
    for r in range(2):
        cfg = {
            "orig_rank": r,
            "hosts": hosts,
            "total_steps": 4,
            "local_bs": 128,
            "use_subprocess": True,
            "timeout": 1.5,
            "min_healthy_galaxies": 2,
            "probe_window_s": 0.3,
            "ready_dir": str(ready_dir),
            "metrics_dir": str(metrics_dir),
            "fault": faults[r],
        }
        p = ctx.Process(target=_elastic_train_worker, args=(cfg, q))
        p.start()
        procs[r] = p

    pid_r1 = int(_wait_file(ready_dir / "killme_step2_r1.pid", timeout=20.0))
    os.kill(pid_r1, signal.SIGKILL)
    procs[1].join(timeout=10.0)
    procs[0].join(timeout=20.0)
    assert procs[0].exitcode == 0

    res0 = q.get(timeout=5.0)
    assert res0["outcome"] == "min_hosts_abort"
    assert res0["err_type"] == "ElasticMinHostsError"
    assert res0["opt_step"] == 1
