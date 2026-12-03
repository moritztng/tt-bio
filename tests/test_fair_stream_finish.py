"""Card-free: a streamed chip in perf/mol1/fair/run.py overlaps fold N's host finish with fold N+1, one in flight."""
import importlib.util
import queue
import sys
import threading
import time
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


def load():
    sys.path.insert(0, str(REPO / "perf"))
    spec = importlib.util.spec_from_file_location("fair_run", REPO / "perf/mol1/fair/run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class State:
    """fold_one takes 50 ms of 'chip', its finish 30 ms of host; every start and end is logged."""

    def __init__(self, coords, overlap=False):
        self.coords, self.log, self.overlap = coords, [], overlap
        self._fold_started = {s: threading.Event() for s in (101, 102, 103, 104)}

    def fold_one(self, path, cfg):
        seed = cfg["seed"]
        self.log.append(("fold>", seed))
        if seed in self._fold_started:
            self._fold_started[seed].set()
        time.sleep(0.05)
        self.coords["c"] = torch.full((5, 4, 3), float(seed))
        self.log.append(("fold<", seed))

        def finish():
            self.log.append(("finish>", seed))
            if self.overlap and (seed + 1) in self._fold_started and seed > 101:
                self._fold_started[seed + 1].wait(0.25)
            time.sleep(0.03)
            self.log.append(("finish<", seed))
            return {"n_tokens": 4, "plddt": seed / 1000}, None, None

        return finish


def run(tmp_path, stream, inline, overlap):
    R = load()
    coords, results = {}, queue.Queue()
    state = State(coords, overlap=overlap)
    a = types.SimpleNamespace(stream=stream, inline_finish=inline, rounds=3, max_attempts=3, seed=101, chips=[0])
    job = tmp_path / "x.yaml"
    job.write_text("x")
    R.rounds(state, a, 0, {}, job, tmp_path, coords, threading.Barrier(1), results, overlap=overlap)
    return state.log, [results.get_nowait() for _ in range(results.qsize())]


def test_stream_overlaps_the_finish_with_the_next_fold(tmp_path):
    log, rs = run(tmp_path, stream=True, inline=False, overlap=True)
    at = {e: i for i, e in enumerate(log)}
    assert at[("finish<", 101)] < at[("fold>", 102)]            # the cold fold finishes in line
    assert at[("fold>", 103)] < at[("finish<", 102)]            # a warm finish runs under the next fold
    assert at[("finish<", 102)] < at[("finish>", 103)]          # at most one finish in flight
    assert [r["finish"] for r in rs] == ["inline", "overlap", "overlap", "overlap"]
    assert [r["seed"] for r in rs] == [101, 102, 103, 104] and not any(r["err"] for r in rs)
    for r in rs:  # each fold reports its own coordinates and metrics, and t1 is after its finish
        ref = torch.full((5, 4, 3), float(r["seed"]))
        assert r["coords_sha256"] == __import__("hashlib").sha256(ref.numpy().tobytes()).hexdigest()
        assert r["plddt"] == r["seed"] / 1000 and r["t1"] - r["t0"] >= 0.08


@pytest.mark.parametrize("stream,inline,overlap", [(True, True, False), (False, False, False)])
def test_inline_finish_keeps_the_serial_order(tmp_path, stream, inline, overlap):
    log, rs = run(tmp_path, stream, inline, overlap)
    seeds = [101, 102, 103, 104]
    assert log == [(k, s) for s in seeds for k in ("fold>", "fold<", "finish>", "finish<")]
    assert [r["finish"] for r in rs] == ["inline"] * 4


def test_a_failing_fold_or_finish_is_a_result(tmp_path):
    R = load()
    results = queue.Queue()

    def boom():
        raise RuntimeError("emit failed")

    R._settle(results, boom, None, None, {"chip": 0, "t0": 0.0})
    R._settle(results, None, "ValueError: fold failed", None, {"chip": 0, "t0": 0.0})
    a, b = results.get_nowait(), results.get_nowait()
    assert "emit failed" in a["err"] and b["err"] == "ValueError: fold failed" and not a["finite"]
